from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ddiffpg.algo.ac_base import ActorCriticBase
from ddiffpg.replay.nstep_replay import NStepReplay
from ddiffpg.utils.torch_util import soft_update
from ddiffpg.utils.common import handle_timeout, DensityTracker, GoalTracker
from ddiffpg.utils.intrinsic import IntrinsicM


@dataclass
class AgentSAC(ActorCriticBase):
    def __post_init__(self):
        super().__post_init__()
        self.critic_target = deepcopy(self.critic)
        self.actor_target = deepcopy(self.actor) if not self.cfg.algo.no_tgt_actor else self.actor

        if self.cfg.algo.alpha is None:
            self.log_alpha = nn.Parameter(torch.zeros(1, device=self.device))
            self.alpha_optim = torch.optim.AdamW([self.log_alpha], lr=self.cfg.algo.alpha_lr, fused=self.cfg.algo.fused_adam_w)

        self.target_entropy = -self.action_dim

        #NOTE: This is not actually used in the DDiffPG agent and the baselines use a default config of nstep=1,
        # which just passes the same data back without any changes. So we'll need to update this with the observation history
        # only if we'll actually want to start using the N-step discounted rewards in the baselines.
        self.n_step_buffer = NStepReplay(self.obs_dim,
                                         self.action_dim,
                                         self.cfg.num_envs,
                                         self.cfg.algo.nstep,
                                         self.obs_hist_dim,
                                         self.goal_obs_dim,
                                         device=self.device)
        
        if 'antmaze' in self.cfg.env.name:
            self.pos_history = DensityTracker(self.cfg.env.env_kwargs, resolution=self.cfg.env.resolution)
        if 'Orpheus' in self.cfg.env.name:
            self.goal_tracker = GoalTracker(limits=(self.cfg.env.goal_max_linear, self.cfg.env.goal_max_angular),
                                            resolution=self.cfg.env.goal_coverage_resolution)
        self.intrinsic = IntrinsicM(self.obs_dim + (self.goal_obs_dim if 'Orpheus' in self.cfg.env.name else 0),
                                    type=self.cfg.intrinsic.type,
                                    env_name=self.cfg.env.name,
                                    normalize=self.cfg.intrinsic.normalize,
                                    pos_enc=self.cfg.intrinsic.pos_enc,
                                    L=self.cfg.intrinsic.L,
                                    fused_adam_w=self.cfg.algo.fused_adam_w,
                                    device=self.device)
        
    def get_alpha(self, detach=True, scalar=False):
        if self.cfg.algo.alpha is None:
            alpha = self.log_alpha.exp()
            if detach:
                alpha = alpha.detach()
            if scalar:
                alpha = alpha.item()
        else:
            alpha = self.cfg.algo.alpha
        return alpha

    def get_actions(self, obs, obs_hist=None, sample=True):
        if self.cfg.algo.obs_norm:
            obs = self.obs_rms.normalize(obs)
        actions = self.actor.get_actions(obs, obs_hist, sample=sample)
        return actions

    @torch.no_grad()
    def explore_env(self, env, timesteps: int, random: bool) -> list:
        obs_dim = (self.obs_dim,) if isinstance(self.obs_dim, int) else self.obs_dim
        traj_obs = torch.empty((self.cfg.num_envs, timesteps) + (*obs_dim,), device=self.device)
        traj_actions = torch.empty((self.cfg.num_envs, timesteps) + (self.action_dim,), device=self.device)
        traj_rewards = torch.empty((self.cfg.num_envs, timesteps), device=self.device)
        traj_next_obs = torch.empty((self.cfg.num_envs, timesteps) + (*obs_dim,), device=self.device)
        traj_dones = torch.empty((self.cfg.num_envs, timesteps), device=self.device)
        traj_obs_hist = None
        if self.obs_hist_dim[0] != 0:
            traj_obs_hist = torch.empty((self.cfg.num_envs, timesteps) + self.obs_hist_dim, device=self.device)
        traj_goal_obs = None
        traj_next_goal_obs = None
        if self.goal_obs_dim != 0:
            traj_goal_obs = torch.empty((self.cfg.num_envs, timesteps) + (self.goal_obs_dim,), device=self.device)
            traj_next_goal_obs = torch.empty((self.cfg.num_envs, timesteps) + (self.goal_obs_dim,), device=self.device)

        obs = self.obs
        obs_hist = self.obs_hist
        for i in range(timesteps):
            if self.cfg.algo.obs_norm:
                self.obs_rms.update(obs['observation'])
            if random:
                #NOTE: Using the built-in env action space sampler instead of a customized function here.
                action = torch.tensor(env.env.action_space.sample(), device=self.cfg.device)
            else:
                action = self.get_actions(obs['observation'], obs_hist, sample=True)

            next_obs, reward, done, next_obs_hist, info = env.step(action)
            self.update_tracker(reward, done)

            # to draw exploration density
            if 'antmaze' in self.cfg.env.name:
                self.pos_history.update_mat(obs['observation'][:, :2].cpu())
            if 'Orpheus' in self.cfg.env.name:
                self.goal_tracker.update_exploration_mat(obs['achieved_goal'].cpu().numpy())

            if self.cfg.algo.handle_timeout:
                done = handle_timeout(done, info)

            if 'success' in info.keys():
                # to draw successful goal density
                if 'Orpheus' in self.cfg.env.name:
                    self.goal_tracker.update_coverage_mat(obs['desired_goal'][info['success']].cpu().numpy())

            traj_obs[:, i] = obs['observation']
            traj_actions[:, i] = action
            traj_dones[:, i] = done
            traj_rewards[:, i] = reward
            traj_next_obs[:, i] = next_obs['observation']
            if traj_obs_hist is not None and obs_hist is not None:
                traj_obs_hist[:, i] = obs_hist
            if traj_goal_obs is not None:
                traj_goal_obs[:, i] = obs['achieved_goal']
            if traj_next_goal_obs is not None:
                traj_next_goal_obs[:, i] = next_obs['achieved_goal']

            obs = next_obs
            obs_hist = next_obs_hist
        self.obs = obs
        self.obs_hist = obs_hist

        traj_rewards = self.cfg.algo.reward_scale * traj_rewards.reshape(self.cfg.num_envs, timesteps, 1)
        traj_dones = traj_dones.reshape(self.cfg.num_envs, timesteps, 1)
        data = self.n_step_buffer.add_to_buffer(traj_obs, traj_actions, traj_rewards, traj_next_obs, traj_dones, traj_obs_hist, traj_goal_obs, traj_next_goal_obs)

        return data, timesteps * self.cfg.num_envs

    def update_net(self, memory):
        critic_loss_list = list()
        critic_grad_list = list()
        actor_loss_list = list()
        actor_grad_list = list()
        dynamic_loss_list = list()
        dynamic_grad_list = list()
        reward_intrinsic_list = list()
        mean_action_list = list()
        for i in range(self.cfg.algo.update_times):
            obs, action, _, reward, next_obs, done, obs_hist, goal_obs, next_goal_obs, _ = memory.sample_batch(self.cfg.algo.batch_size)
            # intrinsic reward
            obs_intrinsic = self.intrinsic.join_obs(obs, goal_obs)
            next_obs_intrinsic = self.intrinsic.join_obs(next_obs, next_goal_obs)
            reward_intrinsic = self.intrinsic.compute_reward(obs_intrinsic, next_obs_intrinsic)
            reward = reward + reward_intrinsic
            reward_intrinsic_list.append(reward_intrinsic.mean().item())

            if self.cfg.algo.obs_norm:
                obs = self.obs_rms.normalize(obs)
                next_obs = self.obs_rms.normalize(next_obs)

            next_obs_hist = None
            if obs_hist is not None:
                next_obs_hist = torch.cat([obs_hist[:, 1:], next_obs[:, None, :]], dim=1)
            critic_loss, critic_grad_norm = self.update_critic(obs, action, reward, next_obs, done, next_obs_hist)
            critic_loss_list.append(critic_loss)
            critic_grad_list.append(critic_grad_norm)

            # update RND
            if self.cfg.intrinsic.type == 'rnd':
                dynamic_loss, dynamic_grad_norm = self.intrinsic.update(obs_intrinsic)
            elif self.cfg.intrinsic.type == 'noveld':
                dynamic_loss, dynamic_grad_norm = self.intrinsic.update(torch.cat([obs_intrinsic, next_obs_intrinsic]))
            else:
                raise NotImplementedError
            dynamic_loss_list.append(dynamic_loss)
            dynamic_grad_list.append(dynamic_grad_norm)

            actor_loss, actor_grad_norm, mean_action = self.update_actor(obs, obs_hist)
            actor_loss_list.append(actor_loss)
            actor_grad_list.append(actor_grad_norm)
            mean_action_list.append(mean_action)

            soft_update(self.critic_target, self.critic, self.cfg.algo.tau)
            if not self.cfg.algo.no_tgt_actor:
                soft_update(self.actor_target, self.actor, self.cfg.algo.tau)

        log_info = {
            "train/critic_loss": np.mean(critic_loss_list),
            "train/actor_loss": np.mean(actor_loss_list),
            "train/dynamic_loss": np.mean(dynamic_loss_list),
            "train/return": self.return_tracker.mean(),
            "train/episode_length": self.step_tracker.mean(),
            "train/actor_grad": np.mean(actor_grad_list),
            "train/critic_grad": np.mean(critic_grad_list),
            "train/dynamic_grad": np.mean(dynamic_grad_list),
            "train/mean_intrinsic": np.mean(reward_intrinsic_list),
            "train/mean_action": np.mean(mean_action_list),
            'train/alpha': self.get_alpha(scalar=True),
        }
        if 'antmaze' in self.cfg.env.name:
            log_info["train/state_coverage"] = self.pos_history.get_density()
        if 'Orpheus' in self.cfg.env.name:
            log_info["train/goal_coverage"] = self.goal_tracker.get_coverage_density()
        return log_info

    def update_critic(self, obs, action, reward, next_obs, done, next_obs_hist=None):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            with torch.no_grad():
                next_actions, _, log_prob = self.actor.get_actions_logprob(next_obs, next_obs_hist)
                target_Q = self.critic_target.get_q_min(next_obs, next_actions) - self.get_alpha() * log_prob
                target_Q = reward + (1 - done) * (self.cfg.algo.gamma ** self.cfg.algo.nstep) * target_Q
            current_Q1, current_Q2 = self.critic.get_q1_q2(obs, action)
            critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
        grad_norm = self.optimizer_update(self.critic_optimizer, critic_loss)
        return critic_loss.item(), grad_norm.item()

    def update_actor(self, obs, obs_hist=None):
        self.critic.requires_grad_(False)
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            actions, _, log_prob = self.actor.get_actions_logprob(obs, obs_hist)
            Q = self.critic.get_q_min(obs, actions)
            actor_loss = (self.get_alpha() * log_prob - Q).mean()
        grad_norm = self.optimizer_update(self.actor_optimizer, actor_loss)
        self.critic.requires_grad_(True)

        if self.cfg.algo.alpha is None:
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
                alpha_loss = (self.get_alpha(detach=False) * (-log_prob - self.target_entropy).detach()).mean()
            self.optimizer_update(self.alpha_optim, alpha_loss)
        return actor_loss.item(), grad_norm.item(), torch.abs(actions).mean().item()

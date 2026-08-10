from copy import deepcopy
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from ddiffpg.algo.ac_base import ActorCriticBase
from ddiffpg.replay.nstep_replay import NStepReplay
from ddiffpg.utils.noise import add_mixed_normal_noise
from ddiffpg.utils.noise import add_normal_noise
from ddiffpg.utils.schedule_util import ExponentialSchedule
from ddiffpg.utils.schedule_util import LinearSchedule
from ddiffpg.utils.torch_util import soft_update
from ddiffpg.utils.common import handle_timeout, DensityTracker, GoalTracker
from ddiffpg.replay.diffusion_replay import DiffusionGoalBuffer
from ddiffpg.utils.distl_util import projection
from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.intrinsic import IntrinsicM
from ddiffpg.utils.embedding import Embedder


@dataclass
class AgentDTDiffPG(ActorCriticBase):
    def __post_init__(self):
        super().__post_init__()
        # TODO(deepcopy): should we avoid deepcopy? (https://github.com/pytorch/tutorials/issues/2177)
        self.critic_target = deepcopy(self.critic)
        self.actor_target = deepcopy(self.actor) if not self.cfg.algo.no_tgt_actor else self.actor

        if self.cfg.algo.noise.decay == 'linear':
            self.noise_scheduler = LinearSchedule(start_val=self.cfg.algo.noise.std_max,
                                                  end_val=self.cfg.algo.noise.std_min,
                                                  total_iters=self.cfg.algo.noise.lin_decay_iters
                                                  )
        elif self.cfg.algo.noise.decay == 'exp':
            self.noise_scheduler = ExponentialSchedule(start_val=self.cfg.algo.noise.std_max,
                                                       gamma=self.cfg.algo.exp_decay_rate,
                                                       end_val=self.cfg.algo.noise.std_min)
        else:
            self.noise_scheduler = None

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

        self.diffusion_buffer = DiffusionGoalBuffer(
                cfg=self.cfg,
                capacity=self.cfg.algo.memory_size,
                obs_dim=self.obs_dim,
                action_dim=self.action_dim,
                num_envs=self.cfg.num_envs,
                max_episode_len=self.max_episode_len,
                obs_hist_dim=self.obs_hist_dim,
                goal_obs_dim=self.goal_obs_dim,
                horizon_len=self.cfg.algo.horizon_len,
                device=self.device
        )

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
        self.reward_mean = deque(maxlen=int(1e4))
        self.explore_n = self.cfg.algo.batch_size
        self.explore_embedding = None
        self.mode_embedding = []
        self.num_mode = 1
        self.exp_scheduler = None
        # sequence of batched actions of shape (B, action_dim)
        self.actions = deque([], maxlen=self.cfg.algo.target_horizon_len)

        if 'Orpheus' in self.cfg.env.name and self.cfg.algo.use_embedding:
            self.embedder = Embedder(
                self.obs_dim,
                self.cfg.algo.embedding_dim,
                hidden_layers=[256],
                fused_adam_w=self.cfg.algo.fused_adam_w,
                device=self.device,
            ).to(self.device)
            if self.cfg.algo.use_compilation:
                self.embedder.compile()
        else:
            self.embedder = None

    def get_actions(self, obs, obs_hist, sample=True):
        if self.cfg.algo.obs_norm:
            obs = self.obs_rms.normalize(obs)
        
        actions = self.actor(obs, obs_hist)

        if sample:
            if self.cfg.algo.noise.type == 'fixed':
                actions = add_normal_noise(actions,
                                           std=self.get_noise_std(),
                                           out_bounds=[-1., 1.])
            elif self.cfg.algo.noise.type == 'mixed':
                actions = add_mixed_normal_noise(actions,
                                                 std_min=self.cfg.algo.noise.std_min,
                                                 std_max=self.cfg.algo.noise.std_max,
                                                 shuffle_std=self.cfg.algo.noise.shuffle_std,
                                                 out_bounds=[-1., 1.])
            else:
                raise NotImplementedError
        return actions

    def get_tgt_policy_actions(self, obs, obs_hist, sample=True):
        actions = self.actor_target(obs, obs_hist)
        if sample:
            actions = add_normal_noise(actions,
                                    std=self.cfg.algo.noise.tgt_pol_std,
                                    noise_bounds=[-self.cfg.algo.noise.tgt_pol_noise_bound,
                                                    self.cfg.algo.noise.tgt_pol_noise_bound],
                                    out_bounds=[-1., 1.])
        return actions
    
    def get_exp_p(self, steps):
        if self.cfg.algo.exp.type == 'fixed':
            p = min(self.cfg.algo.exp.fix_ratio, 1-self.explore_n/self.cfg.algo.batch_size)
        elif self.cfg.algo.exp.type == 'linear':
            if len(self.mode_embedding) != 0 and self.exp_scheduler is None:
                iters = (self.cfg.algo.exp.stop_ratio * self.cfg.max_step - steps) // self.cfg.num_envs
                self.exp_scheduler = LinearSchedule(start_val=0.0,
                                                    end_val=1.0,
                                                    total_iters=iters
                                                    )
                p = self.exp_scheduler.val()
            elif self.exp_scheduler is not None:
                self.exp_scheduler.step()
                p = self.exp_scheduler.val()
            else:
                assert len(self.mode_embedding) == 0
                p = 0.0
        elif self.cfg.algo.exp.type == 'prop':
            p = 1-self.explore_n/self.cfg.algo.batch_size
        else:
            raise NotImplementedError
        
        if steps is not None:
            if steps >= self.cfg.algo.exp.stop_ratio * self.cfg.max_step:
                p = 1.0
        return p
    
    def explore_env(self, env, timesteps: int = 1, random: bool = False, total_steps: int = None) -> list:
        obs_dim = (self.obs_dim,) if isinstance(self.obs_dim, int) else self.obs_dim
        timesteps = timesteps * self.cfg.algo.horizon_len
        traj_states = torch.empty((self.cfg.num_envs, timesteps) + (*obs_dim,)).to(self.device)
        traj_actions = torch.empty((self.cfg.num_envs, timesteps) + (self.action_dim,)).to(self.device)
        traj_rewards = torch.empty((self.cfg.num_envs, timesteps)).to(self.device)
        traj_next_states = torch.empty((self.cfg.num_envs, timesteps) + (*obs_dim,)).to(self.device)
        traj_dones = torch.empty((self.cfg.num_envs, timesteps)).to(self.device)
        traj_states_hist = None
        if self.obs_hist_dim[0] != 0:
            traj_states_hist = torch.empty((self.cfg.num_envs, timesteps) + self.obs_hist_dim, device=self.device)
        traj_goal_obs = None
        traj_next_goal_obs = None
        if self.goal_obs_dim != 0:
            traj_goal_obs = torch.empty((self.cfg.num_envs, timesteps) + (self.goal_obs_dim,), device=self.device)
            traj_next_goal_obs = torch.empty((self.cfg.num_envs, timesteps) + (self.goal_obs_dim,), device=self.device)

        # initialize all steps in an environment according to its index and number of timesteps (assuming worst case
        # of a new horizon at each step) to avoid merging consecutive horizons with the same ids
        env_offset = torch.arange(self.cfg.num_envs, device=self.device).view(-1, 1) * timesteps
        traj_horizon_ids = torch.zeros_like(traj_dones).long() + env_offset
        #TODO(multi-env-horizon): a lot of this horizon and special action management code now has to be duplicated
        # around in multiple places, we should instead create a nice reusable helper module for that
        horizon_lens = torch.ones(self.cfg.num_envs).to(self.device)
        target_horizon_lens = torch.ones(self.cfg.num_envs).to(self.device) * self.cfg.algo.target_horizon_len
        horizon_start_indices = torch.arange(self.cfg.num_envs, device=self.device)
        
        obs = self.obs
        obs_hist = self.obs_hist
        self.p = self.get_exp_p(total_steps)
        for i in range(timesteps):
            if self.cfg.algo.obs_norm:
                self.obs_rms.update(obs['observation'])
            if random:
                #NOTE: Using the built-in env action space sampler instead of a customized function here.
                action = torch.tensor(env.env.action_space.sample(), device=self.cfg.device)
            else:
                target_horizon_start_indices = torch.where(target_horizon_lens <= 0)[0]
                new_horizon_indices = torch.cat([target_horizon_start_indices, horizon_start_indices]).unique()
                if len(new_horizon_indices) != 0:
                    actions_bcp = deepcopy(self.actions)
                    embedded_obs = add_embedding(obs['observation'], self.explore_embedding, p=self.p, modes=self.mode_embedding if self.cfg.algo.exp.mode_embedding else [])
                    actions = self.get_actions(embedded_obs, obs_hist, sample=True)

                    # generate actions according to prediction type (as in diffusion_policy)
                    if self.cfg.algo.predict_only_future_actions:
                        if len(target_horizon_start_indices) != 0:
                            assert torch.all(horizon_start_indices == target_horizon_start_indices)
                        # (B, T, action_dim) -> (T, B, action_dim)
                        self.actions.extend(actions.transpose(0, 1))
                    else:
                        # horizon=10       -> [0,1,2,3,4,5,6,7,8,9]
                        # history=5        -> [0,1,2,3,4]
                        # target_horizon=5 ->         [0,1,2,3,4]
                        start = self.cfg.observation_history_len - 1
                        end = start + self.cfg.algo.target_horizon_len
                        # (B, T, action_dim) -> (T, B, action_dim)
                        self.actions.extend(actions[:, start:end].transpose(0, 1))

                    # NOTE: We're generating new actions for envs, where a new horizon has started or a target horizon was depleted,
                    # but must still keep all previously predicted actions from envs, where any horizon is still valid.
                    inverse_indices = [env_id for env_id in range(self.cfg.num_envs) if env_id not in new_horizon_indices]
                    if len(inverse_indices) != 0:
                        for t, a in enumerate(actions_bcp):
                            self.actions[t][inverse_indices, :] = a[inverse_indices, :]
                    target_horizon_lens[new_horizon_indices] = self.cfg.algo.target_horizon_len
                assert len(self.actions) != 0
                action = self.actions.popleft()
                target_horizon_lens -= 1

            next_obs, reward, done, next_obs_hist, info = env.step(action)
            traj_info = self.update_tracker(reward, done)

            # to draw exploration density
            if 'antmaze' in self.cfg.env.name:
                self.pos_history.update_mat(obs['observation'][:, :2].cpu())
            if 'Orpheus' in self.cfg.env.name:
                self.goal_tracker.update_exploration_mat(obs['achieved_goal'].cpu().numpy())

            # NOTE: If an env episode finishes now, we start a new horizon in the next step.
            terminated_or_truncated = deepcopy(done)
            if self.cfg.algo.handle_timeout:
                done = handle_timeout(done, info)

            # add data to diffusion buffer
            if 'success' in info.keys():
                traj_info['success'] = info['success']
                # to draw successful goal density
                if 'Orpheus' in self.cfg.env.name:
                    self.goal_tracker.update_coverage_mat(obs['desired_goal'][info['success']].cpu().numpy())
            self.diffusion_buffer.add_to_buffer(obs['observation'], action, reward * self.cfg.algo.reward_scale, next_obs['observation'], done, traj_info, obs_hist, obs['achieved_goal'], next_obs['achieved_goal'], horizon_start_indices)

            traj_states[:, i] = obs['observation']
            traj_actions[:, i] = action
            traj_dones[:, i] = done
            traj_rewards[:, i] = reward
            traj_next_states[:, i] = next_obs['observation']
            if traj_states_hist is not None and obs_hist is not None:
                traj_states_hist[:, i] = obs_hist
            if traj_goal_obs is not None:
                traj_goal_obs[:, i] = obs['achieved_goal']
            if traj_next_goal_obs is not None:
                traj_next_goal_obs[:, i] = next_obs['achieved_goal']

            if len(horizon_start_indices) != 0:
                traj_horizon_ids[horizon_start_indices, i:] = 1 + traj_horizon_ids[horizon_start_indices, i].view(-1, 1)
                horizon_lens[horizon_start_indices] = 1
            horizon_lens += 1

            # update horizon start indices for the next step
            horizon_start = torch.zeros_like(terminated_or_truncated)
            horizon_start[horizon_lens > self.cfg.algo.horizon_len] = 1
            horizon_start_indices = torch.where(torch.logical_or(terminated_or_truncated, horizon_start))[0]

            obs = next_obs
            obs_hist = next_obs_hist
        self.obs = obs
        self.obs_hist = obs_hist

        return None, timesteps * self.cfg.num_envs

    def update_net(self):
        critic_loss_list = list()
        critic_grad_list = list()
        actor_loss_list = list()
        actor_grad_list = list()
        dynamic_loss_list = list()
        dynamic_grad_list = list()
        embedding_loss_list = list()
        embedding_grad_list = list()
        reward_intrinsic_list = list()
        mean_action_list = list()
        num_modes_list = list()
        for i in range(self.cfg.algo.update_times):
            data_list = self.diffusion_buffer.sample_batch(self.cfg.algo.batch_size, horizon=True)
            num_modes_list.append(len(data_list))

            # intrinsic reward
            obs, next_obs, reward = [], [], []
            goal_obs, next_goal_obs = [], []
            self.num_mode = len(data_list)
            for i in range(len(data_list)):
                obs.append(data_list[i]["batch"][0])
                next_obs.append(data_list[i]["batch"][4])
                reward.append(data_list[i]["batch"][3])
                if data_list[i]["batch"][7] is not None:
                    goal_obs.append(data_list[i]["batch"][7])
                if data_list[i]["batch"][8] is not None:
                    next_goal_obs.append(data_list[i]["batch"][8])
            obs = torch.cat(obs)
            next_obs = torch.cat(next_obs)
            reward = torch.cat(reward)
            if goal_obs:
                goal_obs = torch.cat(goal_obs)
                obs = self.intrinsic.join_obs(obs, goal_obs)
            if next_goal_obs:
                next_goal_obs = torch.cat(next_goal_obs)
                next_obs = self.intrinsic.join_obs(next_obs, next_goal_obs)
            reward_intrinsic = self.intrinsic.compute_reward(obs, next_obs)
            rewards = reward + reward_intrinsic
            reward_intrinsic_list.append(reward_intrinsic.mean().item())
            
            prev = 0
            return_list, state_list, action_list, state_hist_list = [], [], [], []
            horizon_id_list = []
            self.mode_embedding = []
            for i in range(len(data_list)):
                # perform the critic, intrinsic, and target action updates with all horizon steps as a single squeezed batch
                cur_batch = data_list[i]["batch"][0].shape[0]
                critic_target = data_list[i]["Q"]["target_Q"]

                # add embedding for states
                state = data_list[i]["batch"][0]
                next_state = data_list[i]["batch"][4]
                # for exploratory mode when i == 0
                if i == 0:
                    if "Orpheus" in self.cfg.env.name:
                        #TODO(orpheus-exploration-intrinsic): using the full reward signal to guide initial exploration as well,
                        # decide how we're going to approach this:
                        #   - use it only for the initial mode discovery and then revert to pure intrinsic exploration?
                        #   - always use it for exploration and just let clustering handle any mode separation?
                        #   - use some different smarter scheme for exploration?
                        reward = rewards[prev:prev+cur_batch]
                    else:
                        reward = reward_intrinsic[prev:prev+cur_batch]
                    self.explore_n = state.shape[0]
                    embedding = data_list[i]["embedding"]
                    embedded_state = add_embedding(state, embedding, p=0)
                    embedded_next_state = add_embedding(next_state, embedding, p=0)
                else:
                    reward = rewards[prev:prev+cur_batch]
                    if self.cfg.algo.use_embedding:
                        embedding = data_list[i]["embedding"]
                        self.mode_embedding.append(embedding)
                    else:
                        embedding = torch.zeros(self.cfg.algo.embedding_dim, device=state.device)
                    embedded_state = add_embedding(state, embedding)
                    embedded_next_state = add_embedding(next_state, embedding)

                # update Q
                next_obs_hist = torch.cat([data_list[i]["batch"][6][:, 1:], data_list[i]["batch"][4][:, None, :]], dim=1)
                critic, critic_loss, critic_grad_norm = self.update_critic(
                        critic=data_list[i]["Q"]["Q"], 
                        critic_target=data_list[i]["Q"]["target_Q"], 
                        critic_optimizer=data_list[i]["Q"]["optimizer"], 
                        obs=data_list[i]["batch"][0],
                        action=data_list[i]["batch"][1], 
                        reward=reward, 
                        next_obs=data_list[i]["batch"][4],
                        embedded_next_obs=embedded_next_state,
                        done=data_list[i]["batch"][5],
                        next_obs_hist=next_obs_hist,
                        horizon_ids=data_list[i]["batch"][9])
                soft_update(critic_target, critic, self.cfg.algo.tau)
                critic_loss_list.append(critic_loss)
                critic_grad_list.append(critic_grad_norm)
                
                # get target action
                mean_action, new_action = self.update_target_action(
                        obs=data_list[i]["batch"][0],
                        action=data_list[i]["batch"][2],
                        critic=critic
                        )
                mean_action_list.append(mean_action)

                # update embedder
                #TODO(learned-embedder): we have several options for how to integrate this:
                #  - train embedder as an independent module and only use it for deployment
                #  - chain embedder predictions with observations during training
                if 'Orpheus' in self.cfg.env.name and self.cfg.algo.use_embedding:
                    target_embedding = embedding.unsqueeze(0).repeat(state.shape[0], 1)
                    embedding_loss, embedding_grad_norm = self.embedder.update(state, target_embedding)
                    embedding_loss_list.append(embedding_loss)
                    embedding_grad_list.append(embedding_grad_norm)

                state_list.append(embedded_state)
                action_list.append(new_action)
                state_hist_list.append(data_list[i]["batch"][6])
                horizon_id = data_list[i]["batch"][9]
                if horizon_id_list and (horizon_id_list[-1][-1] == horizon_id[0]):
                    horizon_id += 1
                horizon_id_list.append(horizon_id)
                Q = {"Q": critic, "target_Q": critic_target, "optimizer": data_list[i]["Q"]["optimizer"]}
                return_list.append({
                    "Q": Q,
                    "indices": data_list[i]["indices"],
                    "new_action": new_action
                    })
                prev += cur_batch

            # update diffusion policy
            self.diffusion_buffer.update_target_action(return_list)
            state = torch.cat(state_list)
            target_action = torch.cat(action_list)
            state_hist = torch.cat(state_hist_list)
            horizon_id = torch.cat(horizon_id_list)
            state_horizon = self.reshape_to_horizon(state, horizon_id)
            target_action_horizon = self.reshape_to_horizon(target_action, horizon_id)
            state_hist_horizon = self.reshape_to_horizon(state_hist, horizon_id)
            # extract states according to prediction type (as in diffusion_policy)
            if self.cfg.algo.predict_only_future_actions:
                state_horizon = state_horizon[:, 0]
                state_hist_horizon = state_hist_horizon[:, 0]
            else:
                state_horizon = state_horizon[:, self.cfg.observation_history_len - 1]
                state_hist_horizon = state_hist_horizon[:, self.cfg.observation_history_len - 1]
            actor_loss, actor_grad_norm = self.update_actor(state_horizon, target_action_horizon, state_hist_horizon)
            actor_loss_list.append(actor_loss)
            actor_grad_list.append(actor_grad_norm)

            # update RND
            if self.cfg.intrinsic.type == 'rnd':
                dynamic_loss, dynamic_grad_norm = self.intrinsic.update(obs)
            elif self.cfg.intrinsic.type == 'noveld':
                dynamic_loss, dynamic_grad_norm = self.intrinsic.update(torch.cat([obs, next_obs]))
            else:
                raise NotImplementedError
            dynamic_loss_list.append(dynamic_loss)
            dynamic_grad_list.append(dynamic_grad_norm)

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
            "train/p": self.p,
            "train/num_modes": np.mean(num_modes_list)
        }
        if 'antmaze' in self.cfg.env.name:
            log_info["train/state_coverage"] = self.pos_history.get_density()
        if 'Orpheus' in self.cfg.env.name:
            log_info["train/goal_coverage"] = self.goal_tracker.get_coverage_density()
            if self.cfg.algo.use_embedding:
                log_info["train/embedding_loss"] = np.mean(embedding_loss_list)
                log_info["train/embedding_grad"] = np.mean(embedding_grad_list)
        return log_info
    
    def update_critic(self, critic, critic_target, critic_optimizer, obs, action, reward, next_obs, embedded_next_obs, done, next_obs_hist, horizon_ids):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            with torch.no_grad():
                embedded_next_obs_horizon = self.reshape_to_horizon(embedded_next_obs, horizon_ids)
                next_obs_hist_horizon = self.reshape_to_horizon(next_obs_hist, horizon_ids)
                # extract states according to prediction type
                if self.cfg.algo.predict_only_future_actions:
                    embedded_next_obs_horizon = embedded_next_obs_horizon[:, 0]
                    next_obs_hist_horizon = next_obs_hist_horizon[:, 0]
                else:
                    embedded_next_obs_horizon = embedded_next_obs_horizon[:, self.cfg.observation_history_len - 1]
                    next_obs_hist_horizon = next_obs_hist_horizon[:, self.cfg.observation_history_len - 1]
                next_actions = self.get_tgt_policy_actions(embedded_next_obs_horizon, next_obs_hist_horizon)
                # reshape the batched horizon sequences to a single squeezed batch
                # (B', T, dim) -> (B, dim)
                _, horizon_counts = torch.unique_consecutive(horizon_ids, return_counts=True)
                a = []
                for i in range(horizon_counts.shape[0]):
                    # NOTE: If we didn't receive a full horizon worth of inputs (terminated before collecting enough data),
                    # ignore all actions that would be predicted past the collected horizon sequence. This will also make sure
                    # that the batch size after reshaping matches the original batch size.
                    a.append(next_actions[i, :horizon_counts[i]])
                next_actions = torch.cat(a)

            current_Q1, current_Q2 = critic.get_q1_q2(obs, action)

            if self.cfg.algo.cri_class == "DistributionalDoubleQ":
                with torch.no_grad():
                    target_Q1, target_Q2 = critic_target.get_q1_q2(next_obs, next_actions)
                    target_Q1_projected = projection(next_dist=target_Q1,
                                                            reward=reward,
                                                            done=done,
                                                            gamma=self.cfg.algo.gamma ** self.cfg.algo.nstep,
                                                            v_min=critic.v_min,
                                                            v_max=critic.v_max,
                                                            num_atoms=self.cfg.algo.num_atoms,
                                                            support=critic.z_atoms,
                                                            device=self.device)
                    target_Q2_projected = projection(next_dist=target_Q2,
                                                            reward=reward,
                                                            done=done,
                                                            gamma=self.cfg.algo.gamma ** self.cfg.algo.nstep,
                                                            v_min=critic.v_min,
                                                            v_max=critic.v_max,
                                                            num_atoms=self.cfg.algo.num_atoms,
                                                            support=critic.z_atoms,
                                                            device=self.device)
                    target_Q = torch.min(target_Q1_projected, target_Q2_projected)
                    # NOTE: Instead of creating a distorted mixture of distribution bins, we should pick one from the whole projected distributions,
                    # depending on the minimum from each distribution mean. However, we found borderline improvements and even degradation in some
                    # cases, so we're keeping the original DDiffPG implementation.
                    # target_Q1_projected_mean = torch.sum(target_Q1_projected * critic.z_atoms, dim=1, keepdim=True)
                    # target_Q2_projected_mean = torch.sum(target_Q2_projected * critic.z_atoms, dim=1, keepdim=True)
                    # target_Q = torch.where(target_Q1_projected_mean < target_Q2_projected_mean, target_Q1_projected, target_Q2_projected)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    critic_loss = F.binary_cross_entropy(current_Q1, target_Q) + F.binary_cross_entropy(current_Q2, target_Q)
            elif self.cfg.algo.cri_class == "DoubleQ":
                with torch.no_grad():
                    target_Q = critic_target.get_q_min(next_obs, next_actions)
                    target_Q = reward + (1 - done) * (self.cfg.algo.gamma ** self.cfg.algo.nstep) * target_Q
                critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
            else:
                raise NotImplementedError

        grad_norm = self.optimizer_update(critic_optimizer, critic_loss)
        return critic, critic_loss.item(), grad_norm.item()

    def update_actor(self, obs, target_action, obs_hist):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            actor_loss = self.actor.get_loss(obs, target_action, obs_hist)
        grad_norm = self.optimizer_update(self.actor_optimizer, actor_loss)
        return actor_loss.item(), grad_norm.item()

    def update_target_action(self, obs, action, critic):
        critic.requires_grad_(False)
        lim = 1 - 1e-5
        action.clamp_(-lim, lim)
        action_optimizer = torch.optim.Adam([action], lr=self.cfg.diffusion.action_lr, eps=1e-5, fused=self.cfg.algo.fused_adam)
        for i in range(self.cfg.diffusion.update_times):
            action.requires_grad_(True)
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
                Q = critic.get_q_min(obs, action)
                loss = -Q.mean()
            self.optimizer_update(action_optimizer, loss)
            action.requires_grad_(False)
            action.clamp_(-lim, lim)
        target_action = action.detach()
        update = deepcopy(target_action)
        critic.requires_grad_(True)
        return torch.abs(action).mean().item(), update
    
    def reshape_to_horizon(self, batch, horizon_ids):
        # reshape squeezed batch inputs to batched horizon sequences
        # (B, dim) -> (B', T, dim)
        _, horizon_counts = torch.unique_consecutive(horizon_ids, return_counts=True)
        assert torch.all(horizon_counts <= self.cfg.algo.horizon_len)
        starts = torch.cat([torch.zeros(1, dtype=torch.long, device=horizon_ids.device), torch.where(horizon_ids[1:] != horizon_ids[:-1])[0] + 1])
        ends = starts + horizon_counts
        horizon_batch = []
        for start, end in zip(starts, ends):
            # NOTE: If we have an incomplete chunk (does not contain the full horizon sequence), pad in the remaining missing data.
            chunk = batch[start:end]
            # last value padding
            chunk = torch.cat([chunk, chunk[-1].expand(self.cfg.algo.horizon_len - chunk.shape[0], *chunk.shape[1:])])
            # zero padding
            # chunk = torch.cat([chunk, torch.zeros(self.cfg.algo.horizon_len - chunk.shape[0], *chunk.shape[1:], device=chunk.device)])
            horizon_batch.append(chunk.unsqueeze(0))
        return torch.cat(horizon_batch)

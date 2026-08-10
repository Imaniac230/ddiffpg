from copy import deepcopy
from dataclasses import dataclass

import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ddiffpg.algo.ac_base import ActorCriticBase
from ddiffpg.replay.nstep_replay import NStepReplay
from ddiffpg.utils.noise import add_mixed_normal_noise
from ddiffpg.utils.noise import add_normal_noise
from ddiffpg.utils.torch_util import soft_update
from ddiffpg.utils.common import handle_timeout, DensityTracker, GoalTracker
from ddiffpg.utils.distl_util import projection
from ddiffpg.utils.intrinsic import IntrinsicM
from ddiffpg.models.baseline_helpers import EMA, kerras_boundaries


# https://github.com/Kinyugo/consistency_models/blob/main/consistency_models/consistency_models.py
def timesteps_schedule(
    current_training_step: int,
    total_training_steps: int,
    initial_timesteps: int = 2,
    final_timesteps: int = 150,
) -> int:
    """Implements the proposed timestep discretization schedule.

    Parameters
    ----------
    current_training_step : int
        Current step in the training loop.
    total_training_steps : int
        Total number of steps the model will be trained for.
    initial_timesteps : int, default=2
        Timesteps at the start of training.
    final_timesteps : int, default=150
        Timesteps at the end of training.

    Returns
    -------
    int
        Number of timesteps at the current point in training.
    """
    num_timesteps = final_timesteps**2 - initial_timesteps**2
    num_timesteps = current_training_step * num_timesteps / total_training_steps
    num_timesteps = math.ceil(math.sqrt(num_timesteps + initial_timesteps**2) - 1)

    return num_timesteps + 1


def improved_timesteps_schedule(
    current_training_step: int,
    total_training_steps: int,
    initial_timesteps: int = 10,
    final_timesteps: int = 1280,
) -> int:
    """Implements the improved timestep discretization schedule.

    Parameters
    ----------
    current_training_step : int
        Current step in the training loop.
    total_training_steps : int
        Total number of steps the model will be trained for.
    initial_timesteps : int, default=2
        Timesteps at the start of training.
    final_timesteps : int, default=150
        Timesteps at the end of training.

    Returns
    -------
    int
        Number of timesteps at the current point in training.

    References
    ----------
    [1] [Improved Techniques For Consistency Training](https://arxiv.org/pdf/2310.14189.pdf)
    """
    total_training_steps_prime = math.floor(
        total_training_steps
        / (math.log2(math.floor(final_timesteps / initial_timesteps)) + 1)
    )
    num_timesteps = initial_timesteps * math.pow(
        2, math.floor(current_training_step / total_training_steps_prime)
    )
    num_timesteps = min(num_timesteps, final_timesteps) + 1

    return int(num_timesteps)


def lognormal_timestep_distribution(
    num_samples: int,
    sigmas: Tensor,
    mean: float = -1.1,
    std: float = 2.0,
) -> Tensor:
    """Draws timesteps from a lognormal distribution.

    Parameters
    ----------
    num_samples : int
        Number of samples to draw.
    sigmas : Tensor
        Standard deviations of the noise.
    mean : float, default=-1.1
        Mean of the lognormal distribution.
    std : float, default=2.0
        Standard deviation of the lognormal distribution.

    Returns
    -------
    Tensor
        Timesteps drawn from the lognormal distribution.

    References
    ----------
    [1] [Improved Techniques For Consistency Training](https://arxiv.org/pdf/2310.14189.pdf)
    """
    pdf = torch.erf((torch.log(sigmas[1:]) - mean) / (std * math.sqrt(2))) - torch.erf(
        (torch.log(sigmas[:-1]) - mean) / (std * math.sqrt(2))
    )
    pdf = pdf / pdf.sum()

    timesteps = torch.multinomial(pdf, num_samples, replacement=True)

    return timesteps


@dataclass
class AgentConsistAC(ActorCriticBase):
    def __post_init__(self):
        super().__post_init__()
        self.critic_target = deepcopy(self.critic)

        # NOTE: Implement the EMA actor model as per ConsistencyAC
        self.step = 0
        self.step_start_ema = 1000
        self.ema_decay = 0.995
        self.ema = EMA(self.ema_decay)
        self.ema_actor = deepcopy(self.actor)
        self.update_ema_every = 5
        self.loss_ema = None
        self.adaptive_ema = False
        self.target_ema = 0
        #TODO(consistac-lr-decay): ConsistencyAC also use a cosine lr decay schedule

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

    def get_actions(self, obs, obs_hist=None, sample=True):
        if self.cfg.algo.obs_norm:
            obs = self.obs_rms.normalize(obs)

        actions = self.actor.sample(obs, obs_hist)

        #TODO(conistac-sampling): ConsistencyAC doesn't appear to be differentiating between "deterministic" sampling for evaluation
        # and distribution sampling with added noise as DDiffPG - does not add any additional noise to generated actions
        # decide if we want to use this noise addition from DDiffPG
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
    
    def get_tgt_policy_actions(self, obs, obs_hist=None, sample=True):
        actions = self.ema_actor(obs, obs_hist)

        #TODO(consistac-sampling): ConsistencyAC doesn't appear to be differentiating between "deterministic" sampling for evaluation
        # and distribution sampling with added noise as DDiffPG - does not add any additional noise to generated actions
        # decide if we want to use this noise addition from DDiffPG
        if sample:
            actions = add_normal_noise(actions,
                                    std=self.cfg.algo.noise.tgt_pol_std,
                                    noise_bounds=[-self.cfg.algo.noise.tgt_pol_noise_bound,
                                                    self.cfg.algo.noise.tgt_pol_noise_bound],
                                    out_bounds=[-1., 1.])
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
        self.loss_ema = None
        for i in range(self.cfg.algo.update_times):
            obs, action, target_action, reward, next_obs, done, obs_hist, goal_obs, next_goal_obs, _ = memory.sample_batch(self.cfg.algo.batch_size)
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

            # get target action
            mean_action, new_action = self.update_target_action(
                    obs=obs,
                    action=target_action,
                    critic=self.critic
                    )
            mean_action_list.append(mean_action)

            # update diffusion policy
            memory.update_target_action(new_action)
            actor_loss, actor_grad_norm = self.update_actor(obs, new_action, obs_hist, i)
            actor_loss_list.append(actor_loss)
            actor_grad_list.append(actor_grad_norm)

            # update the EMA actor model as per ConsistencyAC
            if self.step % self.update_ema_every == 0:
                if self.adaptive_ema:
                    self.ema.set(self.target_ema)
                if self.step >= self.step_start_ema:
                    self.ema.update_model_average(self.ema_actor, self.actor)

            soft_update(self.critic_target, self.critic, self.cfg.algo.tau)

            self.step += 1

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
        }
        if 'antmaze' in self.cfg.env.name:
            log_info["train/state_coverage"] = self.pos_history.get_density()
        if 'Orpheus' in self.cfg.env.name:
            log_info["train/goal_coverage"] = self.goal_tracker.get_coverage_density()
        return log_info

    def update_critic(self, obs, action, reward, next_obs, done, next_obs_hist=None):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            with torch.no_grad():
                next_actions = self.get_tgt_policy_actions(next_obs, next_obs_hist)

            current_Q1, current_Q2 = self.critic.get_q1_q2(obs, action)

            if self.cfg.algo.cri_class == "DistributionalDoubleQ":
                with torch.no_grad():
                    target_Q1, target_Q2 = self.critic_target.get_q1_q2(next_obs, next_actions)
                    target_Q1_projected = projection(next_dist=target_Q1,
                                                    reward=reward,
                                                    done=done,
                                                    gamma=self.cfg.algo.gamma ** self.cfg.algo.nstep,
                                                    v_min=self.cfg.algo.v_min,
                                                    v_max=self.cfg.algo.v_max,
                                                    num_atoms=self.cfg.algo.num_atoms,
                                                    support=self.critic.z_atoms,
                                                    device=self.device)
                    target_Q2_projected = projection(next_dist=target_Q2,
                                                    reward=reward,
                                                    done=done,
                                                    gamma=self.cfg.algo.gamma ** self.cfg.algo.nstep,
                                                    v_min=self.cfg.algo.v_min,
                                                    v_max=self.cfg.algo.v_max,
                                                    num_atoms=self.cfg.algo.num_atoms,
                                                    support=self.critic.z_atoms,
                                                    device=self.device)
                    target_Q = torch.min(target_Q1_projected, target_Q2_projected)
                    # NOTE: Instead of creating a distorted mixture of distribution bins, we should pick one from the whole projected distributions,
                    # depending on the minimum from each distribution mean. However, we found borderline improvements and even degradation in some
                    # cases, so we're keeping the original DDiffPG implementation.
                    # target_Q1_projected_mean = torch.sum(target_Q1_projected * self.critic.z_atoms, dim=1, keepdim=True)
                    # target_Q2_projected_mean = torch.sum(target_Q2_projected * self.critic.z_atoms, dim=1, keepdim=True)
                    # target_Q = torch.where(target_Q1_projected_mean < target_Q2_projected_mean, target_Q1_projected, target_Q2_projected)
                with torch.autocast(device_type=self.device.type, enabled=False):
                    critic_loss = F.binary_cross_entropy(current_Q1, target_Q) + F.binary_cross_entropy(current_Q2, target_Q)
            elif self.cfg.algo.cri_class == "DoubleQ":
                with torch.no_grad():
                    #TODO(consistac): implement max_q_backup if necessary
                    target_Q = self.critic_target.get_q_min(next_obs, next_actions)
                    target_Q = reward + (1 - done) * (self.cfg.algo.gamma ** self.cfg.algo.nstep) * target_Q
                    # normalize the target_q
                    if self.cfg.algo.q_norm:
                        target_Q = (target_Q) / (target_Q.std() + 1e-6)
                critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)
            else:
                raise NotImplementedError

        grad_norm = self.optimizer_update(self.critic_optimizer, critic_loss)
        return critic_loss.item(), grad_norm.item()

    # NOTE: Using the combined BC (target action from DDiffPG) and QL loss to match the original ConsistencyAC.
    #TODO(consistac): an online version of ConsistencyAC uses only the Q-value loss, but DDiffPG already propagates
    # the Q-value loss to optimize the target action, so we should decide if we shouldn't only use the BC loss without Q
    # here as in DDiffPG
    def update_actor(self, obs, target_action, obs_hist=None, itr=0):
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.cfg.algo.use_amp):
            # loss for Q-learning
            new_action = self.actor(obs, obs_hist)
            q1_new_action, q2_new_action = self.critic.get_q1_q2(obs, new_action)
            if self.cfg.algo.cri_class == "DistributionalDoubleQ":
                q1_new_action = torch.sum(q1_new_action * self.critic.z_atoms.to(self.device), dim=1)
                q2_new_action = torch.sum(q2_new_action * self.critic.z_atoms.to(self.device), dim=1)
            if np.random.uniform() > 0.5:
                q_loss = - q1_new_action.mean() / q2_new_action.abs().mean().detach()
            else:
                q_loss = - q2_new_action.mean() / q1_new_action.abs().mean().detach()

            if len(obs) > 0:
                # loss for BC with consistency model
                if self.cfg.algo.improved_ct:
                    N = improved_timesteps_schedule(itr, self.cfg.algo.update_times, initial_timesteps=10, final_timesteps=1280)
                else:
                    # N = math.ceil(math.sqrt((itr * (150**2 - 4) / self.cfg.algo.update_times) + 4) - 1) + 1  # s0=2, s1=150
                    N = timesteps_schedule(itr, self.cfg.algo.update_times, initial_timesteps=2, final_timesteps=150) # eqivalent to above

                if self.adaptive_ema:
                    start_scales = 2.0  # s0
                    c = np.log(self.ema_decay) * start_scales  # https://github.com/openai/consistency_models/blob/6d26080c58244555c031dbc63080c0961af74200/cm/script_util.py#L195
                    self.target_ema = np.exp(c / N)
                boundaries = kerras_boundaries(7.0, 0.002, N, self.actor.max_T).to(self.device)

                z = torch.randn_like(target_action)
                if self.cfg.algo.improved_ct:
                    t = lognormal_timestep_distribution(target_action.shape[0], boundaries, mean=-1.1, std=2.0)
                    t = t.view(-1, 1).to(self.device)
                else:
                    t = torch.randint(0, N - 1, (target_action.shape[0], 1), device=self.device)
                t_1 = boundaries[t]
                t_2 = boundaries[t + 1]

                if self.cfg.algo.improved_ct:
                    teacher_model = None  # same as self.actor
                else:
                    teacher_model = self.ema_actor

                bc_loss = self.actor.loss(obs, target_action, z, t_1, t_2, obs_hist, teacher_model)
            else:
                bc_loss = torch.zeros((1,), device=self.device)
            
            mean_bc_loss = bc_loss.mean()
            if self.loss_ema is None:
                self.loss_ema = mean_bc_loss.item()
            else:
                self.loss_ema = 0.9 * self.loss_ema + 0.1 * mean_bc_loss.item()

            if self.cfg.algo.scale_consis_loss:
                delta_t = t_2 - t_1 # shape: (batch_size, 1)
                mean_bc_loss = (100./delta_t * bc_loss).mean()  # this is a simple fix for scale issue; there maybe finer version
            actor_loss = mean_bc_loss + self.cfg.algo.ql.eta * q_loss

        grad_norm = self.optimizer_update(self.actor_optimizer, actor_loss)
        return actor_loss.item(), grad_norm.item()

    def update_target_action(self, obs, action, critic):
        critic.requires_grad_(False)
        lim = 1 - 1e-5
        action.clamp_(-lim, lim)
        action_optimizer = torch.optim.Adam([action], lr=self.cfg.diffusion.action_lr, eps=1e-5)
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

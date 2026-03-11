import torch
import numpy as np

from ddiffpg.utils.common import ObservationTracker


class MujocoEnvWrapper:
    def __init__(
        self,
        env,
        observation_history_len,
        use_observation_history=False,
        eval_mode=False,
        device="cuda:0",
    ):
        self.env = env
        self.observation_space = np.zeros(self.env.observation_space.shape[1])
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.goal_observation_space = np.zeros(0)
        self.max_episode_length = env.unwrapped.spec.max_episode_steps
        self.use_history = use_observation_history
        self.observation_tracker = ObservationTracker(
            self.env.observation_space,
            history_length=observation_history_len,
            eval_mode=eval_mode,
        )
        self.device = torch.device(device)

    def reset(self, seed=None):
        ob, _ = self.env.reset(seed=seed)
        ob_hist = self.observation_tracker.reset(ob)
        ob = {
            "observation": ob,
            "achieved_goal": np.empty(0),
            "desired_goal": np.empty(0),
        }
        return self.cast(ob, dtype=torch.float32), self.cast(
            ob_hist, dtype=torch.float32
        ) if self.use_history else None

    def step(self, actions):
        actions = actions.cpu().numpy()
        next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
        # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
        # But we must make sure to reset the observation history accordingly as well.
        dones = np.logical_or(terminated, truncated)
        done_indices = dones.nonzero()[0]
        if len(done_indices) == 0:
            next_obs_history = self.observation_tracker.update(next_obs)
        else:
            next_obs_history = self.observation_tracker.reset(next_obs, done_indices)
        timeout = torch.tensor(truncated).bool().to(self.device)
        success = torch.tensor(terminated).to(self.device)
        info_ret = {"time_outs": timeout, "success": success}
        next_obs = {
            "observation": next_obs,
            "achieved_goal": np.empty(0),
            "desired_goal": np.empty(0),
        }
        return (
            self.cast(next_obs, dtype=torch.float32),
            self.cast(rewards),
            self.cast(dones).long(),
            self.cast(next_obs_history, dtype=torch.float32)
            if self.use_history
            else None,
            info_ret,
        )

    def cast(self, x, dtype=None):
        if isinstance(x, dict):
            return {
                k: torch.tensor(v, dtype=dtype).to(self.device) for k, v in x.items()
            }
        return torch.tensor(x, dtype=dtype).to(self.device)

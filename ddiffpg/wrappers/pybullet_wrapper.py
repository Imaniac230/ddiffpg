import torch
import numpy as np

from ddiffpg.utils.common import ObservationTracker


class PybulletEnvWrapper:
    def __init__(
        self,
        env,
        observation_history_len,
        use_observation_history=False,
        eval_mode=False,
        device="cuda:0",
    ):
        self.env = env
        self.observation_space = np.zeros(
            self.env.observation_space["observation"].shape[1]
        )
        self.action_space = np.zeros(self.env.action_space.shape[1])
        self.goal_observation_space = np.zeros(
            self.env.observation_space["achieved_goal"].shape[1]
        )
        self.max_episode_length = 100
        self.use_history = use_observation_history
        self.observation_tracker = ObservationTracker(
            self.env.observation_space["observation"],
            history_length=observation_history_len,
            eval_mode=eval_mode,
        )
        self.device = torch.device(device)

    def reset(self, seed=None):
        ob, info = self.env.reset(seed=seed)
        ob_hist = self.observation_tracker.reset(ob["observation"])
        return self.cast(ob), self.cast(ob_hist) if self.use_history else None

    def step(self, actions):
        actions = actions.cpu().numpy()
        next_obs, rewards, terminated, truncated, infos = self.env.step(actions)
        dones = np.logical_or(terminated, truncated)
        # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
        # But we must make sure to reset the observation history accordingly as well.
        done_indices = dones.nonzero()[0]
        if len(done_indices) == 0:
            next_obs_history = self.observation_tracker.update(next_obs["observation"])
        else:
            next_obs_history = self.observation_tracker.reset(
                next_obs["observation"], done_indices
            )
        timeout = torch.tensor(truncated).bool().to(self.device)
        success = torch.tensor(terminated).to(self.device)
        info_ret = {"time_outs": timeout, "success": success}

        return (
            self.cast(next_obs),
            self.cast(rewards),
            self.cast(dones).long(),
            self.cast(next_obs_history) if self.use_history else None,
            info_ret,
        )

    def cast(self, x):
        if isinstance(x, dict):
            return {k: torch.tensor(v).to(self.device) for k, v in x.items()}
        return torch.tensor(x).to(self.device)

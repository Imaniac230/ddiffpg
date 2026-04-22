from dataclasses import dataclass
from typing import Any
import itertools
from gym import spaces
import torch
import numpy as np

from ddiffpg.utils.common import ObservationTracker


class D4RLEnvWrapper:
    def __init__(
        self,
        env,
        episode_len,
        observation_history_len,
        use_observation_history=False,
        eval_mode=False,
        device="cuda:0",
    ):
        self.env = env
        self.observation_space = np.zeros(self.env.observation_space.shape[1])
        self.action_space = np.zeros(self.env.action_space.shape[1])
        # TODO(goal-aware-antmaze): integrate the actual goal obs from env
        self.goal_observation_space = np.zeros(0)
        self.max_episode_length = episode_len
        self.use_history = use_observation_history
        self.observation_tracker = ObservationTracker(
            self.env.observation_space,
            history_length=observation_history_len,
            eval_mode=eval_mode,
        )
        self.device = torch.device(device)

    def reset(self, seed=None):
        ob = self.env.reset(seed=seed)
        ob_hist = self.observation_tracker.reset(ob)
        # TODO(goal-aware-antmaze): integrate the actual goal obs from env
        ob = {
            "observation": ob,
            "achieved_goal": np.empty(0),
            "desired_goal": np.empty(0),
        }
        return self.cast(ob), self.cast(ob_hist) if self.use_history else None

    def step(self, actions):
        actions = actions.cpu().numpy()
        next_obs, rewards, dones, infos = self.env.step(actions)
        # NOTE: Vector env will automatically call reset() on terminated or truncated to each single underlying env.
        # But we must make sure to reset the observation history accordingly as well.
        done_indices = dones.nonzero()[0]
        if len(done_indices) == 0:
            next_obs_history = self.observation_tracker.update(next_obs)
        else:
            next_obs_history = self.observation_tracker.reset(next_obs, done_indices)
        timeout = torch.zeros(dones.shape).bool().to(self.device)
        success = torch.zeros(dones.shape).to(self.device)
        for i in range(len(infos)):
            if len(infos[i]) == 0:
                pass
            else:
                if "TimeLimit.truncated" in infos[i].keys():
                    timeout[i] = infos[i]["TimeLimit.truncated"]
                if "success" in infos[i].keys():
                    success[i] = infos[i]["success"]
        info_ret = {"time_outs": timeout, "success": success}

        # TODO(goal-aware-antmaze): integrate the actual goal obs from env
        next_obs = {
            "observation": next_obs,
            "achieved_goal": np.empty(0),
            "desired_goal": np.empty(0),
        }
        return (
            self.cast(next_obs),
            self.cast(rewards),
            self.cast(dones).long(),
            self.cast(next_obs_history) if self.use_history else None,
            info_ret,
        )

    def cast(self, x):
        if isinstance(x, dict):
            return {k: torch.Tensor(v).to(self.device) for k, v in x.items()}
        return torch.Tensor(x).to(self.device)


@dataclass
class D4RLRPGEnvWrapper:
    env: Any

    def __post_init__(self):
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(self.env.observation_space.shape[1],),
            dtype=np.float32,
        )
        self.observation_space = [self.observation_space for _ in range(5)]
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(self.env.action_space.shape[1],), dtype=np.float32
        )
        self.action_space = [self.action_space for _ in range(5)]
        self._max_episode_steps = 500
        self._max_episode_steps = [self._max_episode_steps for _ in range(5)]
        self.device = torch.device("cuda:0")

    def reset(self):
        ob = self.env.reset()
        return ob

    def step(self, actions):
        next_obs, rewards, dones, infos = self.env.step(actions)
        return next_obs, rewards, dones, infos

    def cast(self, x):
        x = torch.Tensor(x).to(self.device)
        return x


@dataclass
class D4RLConsistencyEnvWrapper:
    env: Any

    def __post_init__(self):
        self.single_observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(self.env.observation_space.shape[1],),
            dtype=np.float32,
        )
        self.observation_space = [self.single_observation_space for _ in range(5)]
        self.single_action_space = spaces.Box(
            -1.0, 1.0, shape=(self.env.action_space.shape[1],), dtype=np.float32
        )
        self.action_space = [self.single_action_space for _ in range(5)]
        self._max_episode_steps = 500
        self._max_episode_steps = [self._max_episode_steps for _ in range(5)]
        self.device = torch.device("cuda:0")

    def reset(self):
        ob = self.env.reset()
        return ob

    def step(self, actions):
        next_obs, rewards, dones, infos = self.env.step(actions)
        return next_obs, rewards, dones, infos

    def cast(self, x):
        x = torch.Tensor(x).to(self.device)
        return x

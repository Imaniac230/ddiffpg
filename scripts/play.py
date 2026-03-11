import torch
import hydra
import gym
import gymnasium
import time
import numpy as np
from collections import deque
from copy import deepcopy
from omegaconf import OmegaConf
from loguru import logger

import ddiffpg
from ddiffpg.algo import alg_name_to_path
from ddiffpg.utils.model_util import load_model
from ddiffpg.utils.common import set_random_seed, preprocess_cfg, load_class_from_path
from ddiffpg.wrappers.d4rl_wrapper import D4RLEnvWrapper
from ddiffpg.wrappers.pybullet_wrapper import PybulletEnvWrapper
from ddiffpg.wrappers.mujoco_wrapper import MujocoEnvWrapper
from ddiffpg.utils.torch_util import add_embedding


def play(args):
    rendering_limit = 4
    play_path: str = "outputs/play/"

    cfg = OmegaConf.load(f"{args.path}/.hydra/config.yaml")
    cfg.artifact = f"{args.path}/models/model.pth"

    # rng = np.random.default_rng()

    is_multimodal_policy = cfg.algo.name in ["DDiffPG", "DTDiffPG"]
    is_transformer_policy = cfg.algo.name in ["DTDiffPG", "TDIPO"]
    cfg = preprocess_cfg(
        cfg, if_ddiffpg=is_multimodal_policy, if_transformer=is_transformer_policy
    )
    set_random_seed(cfg.seed)
    if args.num_envs is not None:
        cfg.num_envs = args.num_envs

    if "antmaze" in cfg.env.name:
        env = gym.make(
            cfg.env.name,
            reward_type=cfg.env.reward_type,
            random_init=cfg.env.random_init,
        )
        episode_len = env._max_episode_steps
        cfg.env.env_kwargs = env.env.env.spec.kwargs
        # NOTE: the deprecated OpenAI gym library that is used here must be a version that does not yet implement
        # the 'human' rendering mode, so the argument here does nothing
        env = D4RLEnvWrapper(
            gym.vector.make(
                cfg.env.name,
                reward_type=cfg.env.reward_type,
                num_envs=cfg.num_envs,
                random_init=cfg.env.random_init,
                render_mode="rgb_array" if cfg.num_envs > rendering_limit else "human",
            ),
            episode_len,
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
        display_env = D4RLEnvWrapper(
            gym.vector.make(
                cfg.env.name,
                reward_type=cfg.env.reward_type,
                num_envs=cfg.eval_num_envs,
                random_init=cfg.env.random_init,
                render_mode="rgb_array"
                if cfg.eval_num_envs > rendering_limit
                else "human",
            ),
            episode_len,
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
    elif "Panda" in cfg.env.name:
        env = PybulletEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                control_type="joints",
                num_envs=cfg.num_envs,
                render_mode="rgb_array" if cfg.num_envs > rendering_limit else "human",
            ),
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
        display_env = PybulletEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                control_type="joints",
                num_envs=cfg.eval_num_envs,
                render_mode="rgb_array"
                if cfg.eval_num_envs > rendering_limit
                else "human",
            ),
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
    else:
        env = MujocoEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                num_envs=cfg.num_envs,
                render_mode="rgb_array" if cfg.num_envs > rendering_limit else "human",
            ),
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
        display_env = MujocoEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                num_envs=cfg.eval_num_envs,
                render_mode="rgb_array"
                if cfg.eval_num_envs > rendering_limit
                else "human",
            ),
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )

    algo_name = cfg.algo.name
    if "Agent" not in algo_name:
        algo_name = "Agent" + algo_name
    agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
    agent = agent_class(env=env, cfg=cfg)
    load_model(agent.actor, "actor", cfg)
    # load_model(agent.critic, "critic", cfg)
    if cfg.algo.obs_norm:
        load_model(agent.obs_rms, "obs_rms", cfg)

    # agent.eval()
    # logger.info(sum([p.numel() for p in agent.parameters()]) / 1e3, 'K parameters')

    actor = agent.actor
    normalizer = agent.obs_rms
    obs, obs_hist = env.reset()
    obs = obs["observation"]
    display_env.reset()

    if is_transformer_policy:
        # sequence of batched actions of shape (B, action_dim)
        actions = deque([], maxlen=cfg.algo.target_horizon_len)
        # TODO(multi-env-horizon): a lot of this horizon and special action management code now has to be duplicated
        # around in multiple places, we should instead create a nice reusable helper module for that
        target_horizon_lens = (
            torch.ones(cfg.num_envs).to(cfg.device) * cfg.algo.target_horizon_len
        )
        horizon_start_indices = torch.arange(cfg.num_envs, device=cfg.device)

    traj_states = []
    all_done = torch.zeros(cfg.num_envs, device=obs.device)
    i = 0

    while True:
        if is_transformer_policy:
            target_horizon_start_indices = torch.where(target_horizon_lens <= 0)[0]
            new_horizon_indices = torch.cat(
                [target_horizon_start_indices, horizon_start_indices]
            ).unique()
            if len(new_horizon_indices) != 0:
                actions_bcp = deepcopy(actions)
                if cfg.algo.obs_norm:
                    obs = normalizer.normalize(obs)
                    action = actor(obs, obs_hist)
                else:
                    if is_multimodal_policy:
                        obs = add_embedding(
                            obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device)
                        )
                    action = actor(obs, obs_hist).detach()

                # generate actions according to prediction type (as in diffusion_policy)
                if cfg.algo.predict_only_future_actions:
                    # (B, T, action_dim) -> (T, B, action_dim)
                    actions.extend(action.transpose(0, 1))
                else:
                    start = cfg.observation_history_len - 1
                    end = start + cfg.algo.target_horizon_len
                    # (B, T, action_dim) -> (T, B, action_dim)
                    actions.extend(action[:, start:end].transpose(0, 1))

                # NOTE: We're generating new actions for envs, where a new horizon has started or a target horizon was depleted,
                # but must still keep all previously predicted actions from envs, where any horizon is still valid.
                inverse_indices = [
                    env_id
                    for env_id in range(cfg.num_envs)
                    if env_id not in new_horizon_indices
                ]
                if len(inverse_indices) != 0:
                    for t, a in enumerate(actions_bcp):
                        actions[t][inverse_indices, :] = a[inverse_indices, :]
                target_horizon_lens[new_horizon_indices] = cfg.algo.target_horizon_len
            assert len(actions) != 0
            action = actions.popleft()
            target_horizon_lens -= 1
        else:
            if cfg.algo.obs_norm:
                obs = normalizer.normalize(obs)
                action = actor(obs, obs_hist)
            else:
                if is_multimodal_policy:
                    obs = add_embedding(
                        obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device)
                    )
                action = actor(obs, obs_hist).detach()
        obs, _, dones, obs_hist, _ = env.step(action)
        obs = obs["observation"]
        # display_env.step(
        #     action[
        #         rng.integers(
        #             low=0, high=cfg.num_envs - 1, size=display_envs, dtype=np.uint8
        #         ).tolist(),
        #         :,
        #     ]
        # )
        if is_transformer_policy:
            horizon_start_indices = torch.where(dones)[0]
        all_done = torch.logical_or(dones, all_done)
        traj_states.append(obs[:, :2].cpu().numpy())
        # print(f"{obs.shape=}")
        # print(f"{action.shape=}")
        i += 1
        if "antmaze" not in cfg.env.name:
            time.sleep(0.1)

        if torch.all(all_done) or (i >= env.max_episode_length):
            if i >= env.max_episode_length:
                logger.error(
                    "max episode length reached before all environments finished"
                )
            if "antmaze" in cfg.env.name and len(traj_states) != 0:
                from ddiffpg.utils.plot_util import plot_traj
                from PIL import Image
                from pathlib import Path

                img = plot_traj(cfg.env.env_kwargs, np.concatenate(traj_states, axis=0))
                Path(play_path + "images").mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(play_path + "images/play_map.png")
            traj_states = []
            all_done = torch.zeros_like(all_done)
            if is_transformer_policy:
                target_horizon_lens = (
                    torch.ones_like(target_horizon_lens) * cfg.algo.target_horizon_len
                )
                horizon_start_indices = torch.arange(cfg.num_envs, device=cfg.device)
            i = 0
            obs, obs_hist = env.reset()
            obs = obs["observation"]
            display_env.reset()
            input("Continue ...")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True)
    parser.add_argument("--num-envs", type=int, default=None)
    args = parser.parse_args()

    play(args)

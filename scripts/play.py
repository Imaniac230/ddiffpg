import torch
import hydra
import gym
import gymnasium
import time
import numpy as np
from omegaconf import DictConfig
from loguru import logger

import ddiffpg
from ddiffpg.algo import alg_name_to_path
from ddiffpg.utils.model_util import load_model
from ddiffpg.utils.common import set_random_seed, preprocess_cfg, load_class_from_path
from ddiffpg.wrappers.d4rl_wrapper import D4RLEnvWrapper
from ddiffpg.wrappers.pybullet_wrapper import PybulletEnvWrapper
from ddiffpg.utils.torch_util import add_embedding


@hydra.main(
    config_path=ddiffpg.LIB_PATH.joinpath("cfg").as_posix(), config_name="default"
)
def play(cfg: DictConfig):
    rendering_limit = 4

    # rng = np.random.default_rng()

    cfg = preprocess_cfg(cfg)
    set_random_seed(cfg.seed)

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
        )
    else:
        env = PybulletEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                control_type="joints",
                num_envs=cfg.num_envs,
                render_mode="rgb_array" if cfg.num_envs > rendering_limit else "human",
            )
        )
        display_env = PybulletEnvWrapper(
            gymnasium.make_vec(
                cfg.env.name,
                control_type="joints",
                num_envs=cfg.eval_num_envs,
                render_mode="rgb_array"
                if cfg.eval_num_envs > rendering_limit
                else "human",
            )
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
    obs, _ = env.reset()
    display_env.reset()

    traj_states = []
    all_done = torch.zeros(cfg.num_envs, device=obs.device)
    i = 0

    while True:
        if cfg.algo.obs_norm:
            obs = normalizer.normalize(obs)
            action = actor(obs)
        else:
            obs = add_embedding(
                obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device)
            )
            action = actor(obs).detach()
        obs, _, dones, _, _ = env.step(action)
        # display_env.step(
        #     action[
        #         rng.integers(
        #             low=0, high=cfg.num_envs - 1, size=display_envs, dtype=np.uint8
        #         ).tolist(),
        #         :,
        #     ]
        # )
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
                Path("images").mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save("images/play_map.png")
            traj_states = []
            all_done = torch.zeros_like(all_done)
            i = 0
            input("Continue ...")


if __name__ == "__main__":
    play()

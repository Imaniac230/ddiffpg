import hydra
import torch
import json
import datetime
import time
import gymnasium
import gym
import numpy as np
from itertools import count
from loguru import logger
from omegaconf import DictConfig
from PIL import Image
from pathlib import Path
from collections import deque
from copy import deepcopy

import ddiffpg
from ddiffpg.algo import alg_name_to_path
from ddiffpg.replay.simple_replay import ReplayBuffer
from ddiffpg.utils.common import (
    load_class_from_path,
    capture_keyboard_interrupt,
    Tracker,
    preprocess_cfg,
    set_random_seed,
)
from ddiffpg.utils.model_util import load_model, save_model
from ddiffpg.wrappers.d4rl_wrapper import D4RLEnvWrapper
from ddiffpg.wrappers.pybullet_wrapper import PybulletEnvWrapper
from ddiffpg.wrappers.mujoco_wrapper import MujocoEnvWrapper
from ddiffpg.utils.plot_util import plot_cluster, plot_traj, plot_hierarchy
from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.stats import visualize


def count_params(module, depth=1, non_embedding=True):
    def count():
        return {
            f"depth_{depth}": {
                f"{n}": sum(
                    0 if (non_embedding and n.endswith("wpe.weight")) else p.numel()
                    for n, p in m.named_parameters()
                )
                for n, m in module.named_children()
            }
        }

    if depth > 1:
        out = count()
        for m in module.children():
            out.update(count_params(m, depth=depth - 1))
        return out

    return count()


@hydra.main(
    config_path=ddiffpg.LIB_PATH.joinpath("cfg").as_posix(),
    config_name="default",
)
def main(cfg: DictConfig):
    torch.set_num_threads(torch.get_num_threads())
    # torch.set_float32_matmul_precision("high")
    # torch.autograd.set_detect_anomaly(True)

    is_off_policy = cfg.algo.name != "PPO"
    is_multimodal_policy = cfg.algo.name in ["DDiffPG", "DTDiffPG"]
    is_transformer_policy = cfg.algo.name in ["DTDiffPG", "TDIPO"]
    cfg = preprocess_cfg(
        cfg, if_ddiffpg=is_multimodal_policy, if_transformer=is_transformer_policy
    )
    set_random_seed(cfg.seed)
    # capture_keyboard_interrupt()
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("images").mkdir(parents=True, exist_ok=True)
    Path("stats").mkdir(parents=True, exist_ok=True)
    stats_file: str = "stats/stats.jsonl"
    time_file: str = "stats/time.txt"
    start_time = time.time()
    with open(stats_file, "w") as f:
        f.write("")
    with open(time_file, "w") as f:
        f.write(f"train start: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")

    logger.info(f"Creating {cfg.num_envs} '{cfg.env.name}' environments.")

    if "antmaze" in cfg.env.name:
        env = gym.make(
            cfg.env.name,
            reward_type=cfg.env.reward_type,
            random_init=cfg.env.random_init,
        )
        episode_len = env._max_episode_steps
        env_kwargs = env.env.env.spec.kwargs
        cfg.env.env_kwargs = env_kwargs
        env = gym.vector.make(
            cfg.env.name,
            reward_type=cfg.env.reward_type,
            num_envs=cfg.num_envs,
            random_init=cfg.env.random_init,
        )
        env.action_space.seed(cfg.seed)
        env = D4RLEnvWrapper(
            env,
            episode_len,
            cfg.observation_history_len,
            cfg.use_obs_history,
            False,
            cfg.device,
        )
        eval_env = gym.vector.make(
            cfg.env.name,
            reward_type=cfg.env.reward_type,
            num_envs=cfg.eval_num_envs,
            random_init=cfg.env.random_init,
        )
        eval_env = D4RLEnvWrapper(
            eval_env,
            episode_len,
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )
    elif "Panda" in cfg.env.name:
        env = gymnasium.vector.make(
            cfg.env.name,
            control_type="joints",
            num_envs=cfg.num_envs,
        )
        env.action_space.seed(cfg.seed)
        env = PybulletEnvWrapper(
            env, cfg.observation_history_len, cfg.use_obs_history, False, cfg.device
        )
        eval_env = gymnasium.vector.make(
            cfg.env.name,
            control_type="joints",
            num_envs=cfg.eval_num_envs,
        )
        eval_env = PybulletEnvWrapper(
            eval_env, cfg.observation_history_len, cfg.use_obs_history, True, cfg.device
        )
    else:
        env = gymnasium.make_vec(
            cfg.env.name,
            num_envs=cfg.num_envs,
        )
        env.action_space.seed(cfg.seed)
        env = MujocoEnvWrapper(
            env,
            cfg.observation_history_len,
            cfg.use_obs_history,
            False,
            cfg.device,
        )
        eval_env = gymnasium.make_vec(
            cfg.env.name,
            num_envs=cfg.eval_num_envs,
        )
        eval_env = MujocoEnvWrapper(
            eval_env,
            cfg.observation_history_len,
            cfg.use_obs_history,
            True,
            cfg.device,
        )

    algo_name = cfg.algo.name
    if "Agent" not in algo_name:
        algo_name = "Agent" + algo_name
    logger.info(f"Creating '{algo_name}' agent.")
    agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
    agent = agent_class(env=env, cfg=cfg)
    # agent = torch.compile(agent)

    if cfg.artifact is not None:
        load_model(agent.actor, "actor", cfg)
        load_model(agent.critic, "critic", cfg)
        if cfg.algo.obs_norm:
            load_model(agent.obs_rms, "obs_rms", cfg)

    logger.info(f"params actor: {count_params(agent.actor, depth=1)}")
    logger.info(f"params critic: {count_params(agent.critic, depth=1)}")
    logger.info(f"params intrinsic: {count_params(agent.intrinsic.rnd_model, depth=1)}")
    if cfg.algo.obs_norm:
        logger.info(f"params obs_rms: {count_params(agent.obs_rms, depth=1)}")

    global_steps = 0
    agent.reset_agent(seed=cfg.seed)
    ret_max = float("-inf")
    checkpoint_target: float = 10.0
    eval_episode: int = 0

    if is_off_policy and not is_multimodal_policy:
        memory = ReplayBuffer(
            capacity=int(cfg.algo.memory_size),
            obs_dim=agent.obs_dim,
            action_dim=agent.action_dim,
            obs_hist_dim=agent.obs_hist_dim,
            goal_obs_dim=agent.goal_obs_dim,
            horizon_len=cfg.algo.horizon_len,
            device=cfg.device,
        )

    logger.info(
        f"Exploring randomly for {cfg.algo.warm_up * (cfg.algo.horizon_len if is_transformer_policy else 1)} steps."
    )
    trajectory, steps = agent.explore_env(env, cfg.algo.warm_up, random=True)
    if is_off_policy and trajectory is not None:
        memory.add_to_buffer(trajectory)
    if is_multimodal_policy:
        agent.diffusion_buffer.update_cluster()
        agent.explore_embedding = agent.diffusion_buffer.embeddings[0]

    if is_transformer_policy:
        # sequence of batched actions of shape (B, action_dim)
        actions = deque([], maxlen=cfg.algo.target_horizon_len)

    for iter_t in count():
        # evaluation
        if iter_t % cfg.eval_freq == 0:
            # update cluster
            if is_multimodal_policy:
                agent.diffusion_buffer.update_cluster()

            num_envs = cfg.eval_num_envs
            max_step = eval_env.max_episode_length
            actor = agent.actor
            normalizer = agent.obs_rms
            return_tracker = Tracker(num_envs)
            step_tracker = Tracker(num_envs)
            current_returns = torch.zeros(
                num_envs, dtype=torch.float32, device=cfg.device
            )
            current_lengths = torch.zeros(
                num_envs, dtype=torch.float32, device=cfg.device
            )
            traj_states = []
            obs, obs_hist = eval_env.reset(seed=cfg.seed + cfg.num_envs + eval_episode)
            obs = obs["observation"]
            eval_episode += 1
            if is_transformer_policy:
                actions.clear()
                # TODO(multi-env-horizon): a lot of this horizon and special action management code now has to be duplicated
                # around in multiple places, we should instead create a nice reusable helper module for that
                target_horizon_lens = (
                    torch.ones(num_envs).to(cfg.device) * cfg.algo.target_horizon_len
                )
                horizon_start_indices = torch.arange(num_envs, device=cfg.device)
            for _ in range(max_step):  # run an episode
                if is_transformer_policy:
                    target_horizon_start_indices = torch.where(
                        target_horizon_lens <= 0
                    )[0]
                    new_horizon_indices = torch.cat(
                        [target_horizon_start_indices, horizon_start_indices]
                    ).unique()
                    if len(new_horizon_indices) != 0:
                        actions_bcp = deepcopy(actions)
                        if cfg.algo.obs_norm:
                            action = actor(normalizer.normalize(obs), obs_hist)
                        else:
                            if is_multimodal_policy:
                                # add random embedding [zeros]
                                obs = add_embedding(
                                    obs,
                                    torch.zeros(
                                        cfg.algo.embedding_dim, device=obs.device
                                    ),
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
                            for env_id in range(num_envs)
                            if env_id not in new_horizon_indices
                        ]
                        if len(inverse_indices) != 0:
                            for t, a in enumerate(actions_bcp):
                                actions[t][inverse_indices, :] = a[inverse_indices, :]
                        target_horizon_lens[new_horizon_indices] = (
                            cfg.algo.target_horizon_len
                        )
                    assert len(actions) != 0
                    action = actions.popleft()
                    target_horizon_lens -= 1
                else:
                    if cfg.algo.obs_norm:
                        action = actor(normalizer.normalize(obs), obs_hist)
                    else:
                        if is_multimodal_policy:
                            # add random embedding [zeros]
                            obs = add_embedding(
                                obs,
                                torch.zeros(cfg.algo.embedding_dim, device=obs.device),
                            )
                        action = actor(obs, obs_hist).detach()
                next_obs, reward, done, next_obs_hist, _ = eval_env.step(action)
                next_obs = next_obs["observation"]
                current_returns += reward
                current_lengths += 1
                traj_states.append(obs[:, :2].cpu().numpy())
                env_done_indices = torch.where(done)[0]
                if is_transformer_policy:
                    horizon_start_indices = env_done_indices
                return_tracker.update(current_returns[env_done_indices])
                step_tracker.update(current_lengths[env_done_indices])
                current_returns[env_done_indices] = 0
                current_lengths[env_done_indices] = 0
                obs = next_obs
                obs_hist = next_obs_hist

            ret_mean = return_tracker.mean()
            step_mean = step_tracker.mean()
            if ret_mean >= ret_max:
                ret_max = ret_mean

            if "antmaze" in cfg.env.name:
                img = plot_traj(env_kwargs, np.concatenate(traj_states, axis=0))
                Image.fromarray(img).save("images/eval_map.png")

            if iter_t % (cfg.eval_freq * 5) == 0:
                if is_multimodal_policy:
                    if agent.diffusion_buffer.plot is not None:
                        traj_list, clusters, Z = agent.diffusion_buffer.plot
                        if "antmaze" in cfg.env.name:
                            cluster_img = plot_cluster(env_kwargs, traj_list, clusters)
                            Image.fromarray(cluster_img).save("images/cluster.png")
                        if Z is not None:
                            print("Hierarchy threshold:", 0.7 * max(Z[:, 2]))
                            hierarchy_img = plot_hierarchy(Z)
                            Image.fromarray(hierarchy_img).save("images/hierarchy.png")

                    if "antmaze" in cfg.env.name:
                        if agent.diffusion_buffer.unsuccess_plot is not None:
                            traj_list, clusters = agent.diffusion_buffer.unsuccess_plot
                            cluster_img = plot_cluster(env_kwargs, traj_list, clusters)
                            Image.fromarray(cluster_img).save(
                                "images/unsuccess_cluster.png"
                            )

                    Q_dicts = []
                    for Q in agent.diffusion_buffer.Qs:
                        Q_dicts.append(Q["Q"].state_dict())
                else:
                    Q_dicts = agent.critic.state_dict()

                if "antmaze" in cfg.env.name:
                    explore_img = agent.pos_history.plot_heatmap()
                    Image.fromarray(explore_img).save("images/exploration_map.png")

                save_model(
                    path="models/model.pth",
                    actor=actor.state_dict(),
                    critic=Q_dicts,
                    rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                    ret_max=f"{ret_mean}",
                    embedding=agent.diffusion_buffer.embeddings
                    if is_multimodal_policy
                    else None,
                    coverage=agent.pos_history.mat
                    if "antmaze" in cfg.env.name
                    else None,
                )

            if (ret_mean - checkpoint_target) > 1:
                if is_multimodal_policy:
                    Q_dicts = []
                    for Q in agent.diffusion_buffer.Qs:
                        Q_dicts.append(Q["Q"].state_dict())
                else:
                    Q_dicts = agent.critic.state_dict()
                save_model(
                    path="models/model_best.pth",
                    actor=actor.state_dict(),
                    critic=Q_dicts,
                    rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                    ret_max=f"{ret_mean}",
                    embedding=agent.diffusion_buffer.embeddings
                    if is_multimodal_policy
                    else None,
                    coverage=agent.pos_history.mat
                    if "antmaze" in cfg.env.name
                    else None,
                )
                checkpoint_target = ret_mean

            eval_info = {
                "eval/return": ret_mean,
                "eval/episode_length": step_mean,
                "global_steps": global_steps,
            }
            eval_info = {
                k: v.item() if hasattr(v, "item") else v for k, v in eval_info.items()
            }
            with open(stats_file, "a") as f:
                json.dump(eval_info, f)
                f.write("\n")
            eval_info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in eval_info.items()
            }
            logger.info(f"{eval_info}")
            visualize(stats_file)

        if is_multimodal_policy:
            trajectory, steps = agent.explore_env(
                env,
                1 if is_transformer_policy else cfg.algo.horizon_len,
                random=False,
                total_steps=global_steps,
            )
        else:
            trajectory, steps = agent.explore_env(
                env,
                1 if is_transformer_policy else cfg.algo.horizon_len,
                random=False,
            )
        global_steps += steps

        agent.update_actor_lr(global_steps)

        if is_multimodal_policy:
            log_info = agent.update_net()
        elif is_off_policy:
            if trajectory is not None:
                memory.add_to_buffer(trajectory)
            log_info = agent.update_net(memory)
        else:
            log_info = agent.update_net(trajectory)

        if iter_t % cfg.log_freq == 0:
            log_info["train/actor_lr"] = agent.actor_lr
            log_info["global_steps"] = global_steps
            log_info["total_time"] = time.time() - start_time
            log_info = {
                k: v.item() if hasattr(v, "item") else v for k, v in log_info.items()
            }
            with open(stats_file, "a") as f:
                json.dump(log_info, f)
                f.write("\n")
            log_info = {
                k: f"{v:.4f}" if isinstance(v, float) else v
                for k, v in log_info.items()
            }
            logger.info(f"{log_info}")

        if global_steps > cfg.max_step:
            break

    visualize(stats_file)
    total_time = time.time() - start_time
    with open(time_file, "a") as f:
        f.write(f"train end: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"total train time: {total_time / (60 * 60)} h ({total_time} s)\n")


if __name__ == "__main__":
    main()

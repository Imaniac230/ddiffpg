from itertools import count
import hydra
import wandb
import gymnasium
import gym
import numpy as np
import torch
import json
import datetime
import time
# import logging
from loguru import logger
from omegaconf import DictConfig
from PIL import Image
from pathlib import Path
from collections import deque
from copy import deepcopy

import ddiffpg
from ddiffpg.algo import alg_name_to_path
from ddiffpg.utils.common import init_wandb
from ddiffpg.utils.common import load_class_from_path
from ddiffpg.utils.common import set_random_seed
from ddiffpg.utils.common import capture_keyboard_interrupt
from ddiffpg.utils.model_util import load_model
from ddiffpg.utils.model_util import save_model
from ddiffpg.wrappers.d4rl_wrapper import D4RLEnvWrapper
from ddiffpg.wrappers.pybullet_wrapper import PybulletEnvWrapper
from ddiffpg.utils.common import Tracker, preprocess_cfg
from ddiffpg.utils.plot_util import plot_cluster, plot_traj, plot_hierarchy
from ddiffpg.utils.torch_util import add_embedding
from ddiffpg.utils.stats import visualize


@hydra.main(config_path=ddiffpg.LIB_PATH.joinpath('cfg').as_posix(), config_name="default")
def main(cfg: DictConfig):
    is_transformer_policy = cfg.algo.name == "DTDiffPG"
    cfg = preprocess_cfg(cfg, if_transformer=is_transformer_policy)
    set_random_seed(cfg.seed)
    # capture_keyboard_interrupt()
    # wandb_run = init_wandb(cfg)
    Path('models').mkdir(parents=True, exist_ok=True)
    Path('images').mkdir(parents=True, exist_ok=True)
    Path('stats').mkdir(parents=True, exist_ok=True)
    stats_file: str = "stats/stats.jsonl"
    time_file: str = "stats/time.txt"
    start_time = time.time()
    with open(stats_file, "w") as f:
        f.write("")
    with open(time_file, "w") as f:
        f.write(f"train start: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
    
    if 'antmaze' in cfg.env.name:
        env = gym.make(cfg.env.name, reward_type=cfg.env.reward_type, random_init=cfg.env.random_init)
        episode_len = env._max_episode_steps
        env_kwargs = env.env.env.spec.kwargs
        cfg.env.env_kwargs = env_kwargs
        env = gym.vector.make(cfg.env.name, reward_type=cfg.env.reward_type, num_envs=cfg.num_envs, random_init=cfg.env.random_init)
        env = D4RLEnvWrapper(env, episode_len, cfg.observation_history_len, cfg.use_obs_history, False, cfg.device)
        eval_env = gym.vector.make(cfg.env.name, reward_type=cfg.env.reward_type, num_envs=cfg.eval_num_envs, random_init=cfg.env.random_init)
        eval_env = D4RLEnvWrapper(eval_env, episode_len, cfg.observation_history_len, cfg.use_obs_history, True, cfg.device)
    else:
        env = gymnasium.vector.make(cfg.env.name, control_type='joints', num_envs=cfg.num_envs)
        env = PybulletEnvWrapper(env, cfg.observation_history_len, cfg.use_obs_history, False, cfg.device)
        eval_env = gymnasium.vector.make(cfg.env.name, control_type='joints', num_envs=cfg.eval_num_envs)
        eval_env = PybulletEnvWrapper(eval_env, cfg.observation_history_len, cfg.use_obs_history, True, cfg.device)

    algo_name = cfg.algo.name
    if 'Agent' not in algo_name:
        algo_name = 'Agent' + algo_name
    agent_class = load_class_from_path(algo_name, alg_name_to_path[algo_name])
    agent = agent_class(env=env, cfg=cfg)

    if cfg.artifact is not None:
        load_model(agent.actor, "actor", cfg)
        load_model(agent.critic, "critic", cfg)
        if cfg.algo.obs_norm:
            load_model(agent.obs_rms, "obs_rms", cfg)

    global_steps = 0
    agent.reset_agent()
    ret_max = float('-inf')
    checkpoint_target: float = 5.0

    _, steps = agent.explore_env(env, cfg.algo.warm_up, random=True)
    agent.diffusion_buffer.update_cluster()
    agent.explore_embedding = agent.diffusion_buffer.embeddings[0]

    if is_transformer_policy:
        # sequence of batched actions of shape (B, action_dim)
        actions = deque([], maxlen=cfg.algo.target_horizon_len)

    for iter_t in count():
        # evaluation
        if iter_t % cfg.eval_freq == 0:
            # update cluster
            agent.diffusion_buffer.update_cluster() 

            num_envs = cfg.eval_num_envs
            max_step = eval_env.max_episode_length
            actor = agent.actor
            normalizer = agent.obs_rms
            return_tracker = Tracker(num_envs)
            step_tracker = Tracker(num_envs)
            current_returns = torch.zeros(num_envs, dtype=torch.float32, device=cfg.device)
            current_lengths = torch.zeros(num_envs, dtype=torch.float32, device=cfg.device)
            traj_states = []
            obs, obs_hist = eval_env.reset()
            obs = obs["observation"]
            if is_transformer_policy:
                actions.clear()
                # TODO(multi-env-horizon): a lot of this horizon and special action management code now has to be duplicated
                # around in multiple places, we should instead create a nice reusable helper module for that
                target_horizon_lens = torch.ones(num_envs).to(cfg.device) * cfg.algo.target_horizon_len
                horizon_start_indices = torch.arange(num_envs, device=cfg.device)
            for _ in range(max_step):  # run an episode
                if is_transformer_policy:
                    target_horizon_start_indices = torch.where(target_horizon_lens <= 0)[0]
                    new_horizon_indices = torch.cat(
                        [target_horizon_start_indices, horizon_start_indices]
                    ).unique()
                    if len(new_horizon_indices) != 0:
                        actions_bcp = deepcopy(actions)
                        if cfg.algo.obs_norm:
                            action = actor(normalizer.normalize(obs), obs_hist)
                        else:
                            # add random embedding [zeros]
                            obs = add_embedding(obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device))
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
                        inverse_indices = [env_id for env_id in range(num_envs) if env_id not in new_horizon_indices]
                        if len(inverse_indices) != 0:
                            for t, a in enumerate(actions_bcp):
                                actions[t][inverse_indices, :] = a[inverse_indices, :]
                        target_horizon_lens[new_horizon_indices] = cfg.algo.target_horizon_len
                    assert len(actions) != 0
                    action = actions.popleft()
                    target_horizon_lens -= 1
                else:
                    if cfg.algo.obs_norm:
                        action = actor(normalizer.normalize(obs), obs_hist)
                    else:
                        # add random embedding [zeros]
                        obs = add_embedding(obs, torch.zeros(cfg.algo.embedding_dim, device=obs.device))
                        action = actor(obs, obs_hist).detach()
                next_obs, reward, done, next_obs_hist, info = eval_env.step(action)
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

            if 'antmaze' in cfg.env.name and len(traj_states) != 0:
                img = plot_traj(env_kwargs, np.concatenate(traj_states, axis=0))
                # img = wandb.Image(img)
                # wandb.log({'eval/map': img})
                Image.fromarray(img).save("images/eval_map.png")

            if iter_t % (cfg.eval_freq * 5) == 0:
                if agent.diffusion_buffer.plot is not None:
                    traj_list, clusters, Z = agent.diffusion_buffer.plot
                    if 'antmaze' in cfg.env.name:
                        cluster_img = plot_cluster(env_kwargs, traj_list, clusters)
                        # cluster_img = wandb.Image(cluster_img)
                        # wandb.log({'cluster': cluster_img})
                        Image.fromarray(cluster_img).save("images/cluster.png")
                    if Z is not None:
                        print("Hierarchy threshold:", 0.7*max(Z[:,2]))
                        hierarchy_img = plot_hierarchy(Z)
                        # hierarchy_img = wandb.Image(hierarchy_img)
                        # wandb.log({'hierarchy': hierarchy_img})
                        Image.fromarray(hierarchy_img).save("images/hierarchy.png")

                if 'antmaze' in cfg.env.name:
                    if agent.diffusion_buffer.unsuccess_plot is not None:
                        traj_list, clusters = agent.diffusion_buffer.unsuccess_plot
                        cluster_img = plot_cluster(env_kwargs, traj_list, clusters)
                        # cluster_img = wandb.Image(cluster_img)
                        # wandb.log({'unsuccess_cluster': cluster_img})
                        Image.fromarray(cluster_img).save("images/unsuccess_cluster.png")

                    explore_img = agent.pos_history.plot_heatmap()
                    # explore_img = wandb.Image(explore_img)
                    # wandb.log({'exploration_map': explore_img})
                    Image.fromarray(explore_img).save("images/exploration_map.png")
                
                Q_dicts = []
                for Q in agent.diffusion_buffer.Qs:
                    Q_dicts.append(Q["Q"].state_dict())
                save_model(path="models/model.pth",
                       actor=actor.state_dict(),
                       critic=Q_dicts,
                       rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                       ret_max=f'{ret_mean}',
                       embedding=agent.diffusion_buffer.embeddings,
                       coverage=agent.pos_history.mat if 'antmaze' in cfg.env.name else None,
                    #    wandb_run=wandb_run,
                       )

            # NOTE: Also saving the best achieved eval checkpoint.
            if (ret_mean - checkpoint_target) > 1:
                Q_dicts = []
                for Q in agent.diffusion_buffer.Qs:
                    Q_dicts.append(Q["Q"].state_dict())
                save_model(
                    path="models/model_best.pth",
                    actor=actor.state_dict(),
                    critic=Q_dicts,
                    rms=normalizer.get_states() if cfg.algo.obs_norm else None,
                    ret_max=f"{ret_mean}",
                    embedding=agent.diffusion_buffer.embeddings,
                    coverage=agent.pos_history.mat if 'antmaze' in cfg.env.name else None,
                    # wandb_run=wandb_run,
                )
                checkpoint_target = ret_mean

            # wandb.log({'eval/return': ret_mean,
            #             'eval/episode_length': step_mean,
            #            })
            eval_info = {
                "eval/return": ret_mean.item(),
                "eval/episode_length": step_mean.item(),
                "global_steps": global_steps,
            }
            with open(stats_file, "a") as f:
                json.dump(eval_info, f)
                f.write("\n")
            eval_info = {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in eval_info.items()}
            logger.info(f'{eval_info}')
            visualize(stats_file)
        
        _, steps = agent.explore_env(
            env,
            1 if is_transformer_policy else cfg.algo.horizon_len,
            random=False,
            total_steps=global_steps,
        )
        global_steps += steps
        agent.update_actor_lr(global_steps)
        log_info = agent.update_net()

        if iter_t % cfg.log_freq == 0:
            log_info["train/actor_lr"] = agent.actor_lr
            log_info['global_steps'] = global_steps
            log_info['total_time'] = time.time() - start_time
            # wandb.log(log_info, step=global_steps)
            log_info = {k: v.item() if hasattr(v, 'item') else v for k, v in log_info.items()}
            with open(stats_file, "a") as f:
                json.dump(log_info, f)
                f.write("\n")
            log_info = {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in log_info.items()}
            logger.info(f'{log_info}')

        if global_steps > cfg.max_step:
            break

    visualize(stats_file)
    total_time = time.time() - start_time
    with open(time_file, "a") as f:
        f.write(f"train end: {datetime.datetime.now():%Y-%m-%d %H:%M:%S}\n")
        f.write(f"total train time: {total_time / (60 * 60)} h ({total_time} s)\n")


if __name__ == '__main__':
    main()

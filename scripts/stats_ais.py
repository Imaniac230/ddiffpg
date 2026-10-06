import json
import os
from loguru import logger
from omegaconf import OmegaConf
from pathlib import Path
from typing import List, Tuple
from copy import deepcopy
import numpy as np
import sys

# NOTE: Force using the pip matplotlib version to avoid the stupid conflicts.
# We cannot simply remove the apt version, since some ROS packages depend on it
# and we don't want to setup virtualenv just for this crap.
for mod in list(sys.modules):
    if mod.startswith("mpl_toolkits"):
        del sys.modules[mod]
sys.path.remove("/usr/lib/python3/dist-packages")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import EngFormatter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402


def fill_length(data: List[np.ndarray]) -> List[np.ndarray]:
    out = deepcopy(data)

    max_len: int = 0
    for d in data:
        if len(d) > max_len:
            max_len = len(d)

    for idx, d in enumerate(data):
        if len(d) < max_len:
            out[idx] = np.concatenate([d, np.ones(max_len - len(d)) * d[-1]])

    return out


def to_axes(
    x: List[np.ndarray],
    y: List[np.ndarray],
    step_scale: float = 1,
    std_scale: float = 1,
    ret_max: int = 1,
) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    if x:
        x = fill_length(x)
        x = np.stack(x)
        x = x[0, :]
        x = x[0 : int(round(step_scale * len(x)))]
    else:
        x = np.array(x)

    if y:
        y = fill_length(y)
        y = np.stack(y)
        y_mean = y.mean(axis=0)
        y_std = y.std(axis=0)
        y_mean = y_mean[0 : int(round(step_scale * len(y_mean)))]
        y_std = y_std[0 : int(round(step_scale * len(y_std)))]
        y_mean /= ret_max
        y_std /= ret_max
        y_std *= std_scale
    else:
        y_mean = y_std = np.array(y)

    return x, (y_mean, y_std)


def should_ignore(env_path: str, algo_path: str, algo_iter: str) -> bool:
    if "ignore" in algo_path:
        return True
    if "bad" in algo_iter or "ignore" in algo_iter:
        return True
    ###
    # fmt: off
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["2", "3", "5", "6", "7", "11", "hist_2", "hist_3", "hist_5", "hist_6", "hist_7", "hist_11"]:
    #     return True
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["8", "9", "hist_8", "hist_9"]:
    #     return True
    # if "antmaze2" in env_path and algo_path in ["td3"] and algo_iter in ["6", "12", "hist_6", "hist_12"]:
    #     return True
    # if "humanoid" in env_path and algo_path in ["td3"] and algo_iter in ["4", "6", "7", "hist_4", "hist_6", "hist_7"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter in ["1", "2", "3", "5", "10", "hist_1", "hist_2", "hist_3", "hist_5", "hist_10"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["1", "2", "4", "5", "6", "8", "9", "10", "11", "12", "13", "hist_1", "hist_2", "hist_4", "hist_5", "hist_6", "hist_8", "hist_9", "hist_10", "hist_11", "hist_12", "hist_13"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["7", "hist_7"]:
    #     return True
    # if "antmaze1" in env_path and algo_path in ["sac"] and algo_iter in ["5", "hist_5"]:
    #     return True
    # if "antmaze1" in env_path and algo_path in ["dipo"] and algo_iter in ["8", "hist_8"]:
    #     return True
    # if algo_path in ["dipo", "sac"]:
    #     return True
    # if "hist_" not in algo_iter:
    #     return True
    # if algo_iter in ["1", "2", "5", "7", "12", "13", "hist_1", "hist_2", "hist_5", "hist_7", "hist_12", "hist_13"]:
    #     return True
    # fmt: on
    ###
    return False


def should_ignore_grads(env_path: str, algo_path: str, algo_iter: str) -> bool:
    if "ignore" in algo_path:
        return True
    if "bad" in algo_iter or "ignore" in algo_iter:
        return True
    ###
    # fmt: off
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["hist_2", "hist_3", "hist_5", "hist_6", "hist_7", "hist_11"]:
    #     return True
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["hist_8", "hist_9"]:
    #     return True
    # antmaze1 with delayed updates
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["hist_1", "hist_4", "hist_5", "hist_8", "hist_9", "hist_12"]:
    #     return True
    # if "antmaze1" in env_path and algo_path in ["td3"] and algo_iter in ["hist_2"]:
    #     return True
    # if "antmaze2" in env_path and algo_path in ["td3"] and algo_iter in ["hist_6", "hist_12"]:
    #     return True
    # antmaze2 with delayed updates
    # if "antmaze2" in env_path and algo_path in ["td3"] and algo_iter in ["hist_3", "hist_5", "hist_6", "hist_11", "hist_12", "hist_13"]:
    #     return True
    # if "humanoid" in env_path and algo_path in ["td3"] and algo_iter in ["hist_4", "hist_6", "hist_7"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter in ["1", "2", "3", "5", "10"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and "hist_" in algo_iter:
    #     return True
    # panda_cabinet with delayed updates
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter in ["6"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter in ["hist_1", "hist_3", "hist_4", "hist_5", "hist_6", "hist_7", "hist_8", "hist_9", "hist_10", "hist_11"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter in ["hist_2", "hist_13"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["hist_1", "hist_2", "hist_4", "hist_5", "hist_6", "hist_8", "hist_9", "hist_10", "hist_11", "hist_12", "hist_13"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["hist_7"]:
    #     return True
    # panda_drawer with delayed updates
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["10"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["hist_2", "hist_3", "hist_5", "hist_10", "hist_11", "hist_12", "hist_13"]:
    #     return True
    # if "panda_drawer" in env_path and algo_path in ["td3"] and algo_iter in ["hist_1", "hist_4", "hist_6", "hist_9"]:
    #     return True
    # if algo_path in ["sac", "dipo"]:
    #     return True
    # if "panda_cabinet" in env_path and algo_path in ["td3"] and algo_iter not in ["hist_13"]:
    #     return True
    # fmt: on
    ###
    return False


def should_ignore_data(env_path: str, algo_path: str, algo_iter: str) -> bool:
    if "ignore" in algo_path:
        return True
    if "bad" in algo_iter or "ignore" in algo_iter:
        return True
    ###
    # fmt: off
    # if algo_path not in ["dipo"]:
    #     return True
    # best
    # if algo_path in ["sac"] and algo_iter not in ["10", "hist_11"]:
    #     return True
    # if algo_path in ["td3"] and algo_iter not in ["11", "hist_12"]:
    #     return True
    # if algo_path in ["dipo"] and algo_iter not in ["1", "hist_9"]:
    #     return True
    # if algo_path in ["sac"] and algo_iter not in ["9", "10", "hist_4"]:
    #     return True
    # bottoms
    # if algo_path in ["sac"] and algo_iter not in ["9", "10", "hist_2", "hist_4", "hist_6", "hist_10", "hist_13"]:
    #     return True
    if algo_path in ["td3"] and algo_iter not in ["2", "3", "5", "7", "8", "11", "12", "13", "hist_2", "hist_12", "hist_13"]:
        return True
    # if algo_path in ["dipo"] and algo_iter not in ["2", "4", "hist_6", "hist_10", "hist_11"]:
    #     return True
    # tops
    if algo_path in ["sac"] and algo_iter not in ["3", "4", "6", "8", "11", "hist_1", "hist_5", "hist_7", "hist_11", "hist_12"]:
        return True
    # if algo_path in ["td3"]:
    #     return True
    if algo_path in ["dipo"] and algo_iter not in ["1", "5", "12", "hist_9"]:
        return True
    # fmt: on
    ###
    return False


def parse_returns(env_path: str):
    returns = dict()
    for algo_path in os.listdir(env_path):
        if algo_path == "images":
            continue
        returns[algo_path] = {"eval": [], "train": [], "cfg": []}
        for algo_iter in os.listdir(Path(env_path, algo_path)):
            if should_ignore(env_path, algo_path, algo_iter):
                continue
            log_file = Path(env_path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # extract (step, val) items from data
            returns_xy = {"eval": [], "train": []}
            for d in data:
                if "eval/return" in d:
                    returns_xy["eval"].append((d["global_steps"], d["eval/return"]))
                if "train/return" in d:
                    returns_xy["train"].append((d["global_steps"], d["train/return"]))
            # unpack the list of tuples to tuple of lists
            for k, v in returns_xy.items():
                returns_xy[k] = list(zip(*v))
            returns[algo_path]["eval"].append(returns_xy["eval"])
            returns[algo_path]["train"].append(returns_xy["train"])
            returns[algo_path]["cfg"].append(cfg)
    return returns


def parse_grads(env_path: str):
    grads = dict()
    for algo_path in os.listdir(env_path):
        if algo_path == "images":
            continue
        grads[algo_path] = {
            "actor": [],
            "critic": [],
            "dynamic": [],
            "mean_action": [],
            "cfg": [],
        }
        for algo_iter in os.listdir(Path(env_path, algo_path)):
            if should_ignore_grads(env_path, algo_path, algo_iter):
                continue
            log_file = Path(env_path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # extract (step, val) items from data
            grads_xy = {"actor": [], "critic": [], "dynamic": [], "mean_action": []}
            for d in data:
                if "train/actor_grad" in d:
                    grads_xy["actor"].append((d["global_steps"], d["train/actor_grad"]))
                if "train/critic_grad" in d:
                    grads_xy["critic"].append(
                        (d["global_steps"], d["train/critic_grad"])
                    )
                if "train/dynamic_grad" in d:
                    grads_xy["dynamic"].append(
                        (d["global_steps"], d["train/dynamic_grad"])
                    )
                if "train/mean_action" in d:
                    grads_xy["mean_action"].append(
                        (d["global_steps"], d["train/mean_action"])
                    )
            # unpack the list of tuples to tuple of lists
            for k, v in grads_xy.items():
                grads_xy[k] = list(zip(*v))
            grads[algo_path]["actor"].append(grads_xy["actor"])
            grads[algo_path]["critic"].append(grads_xy["critic"])
            grads[algo_path]["dynamic"].append(grads_xy["dynamic"])
            grads[algo_path]["mean_action"].append(grads_xy["mean_action"])
            grads[algo_path]["cfg"].append(cfg)
    return grads


def parse_times(env_path: str):
    times = dict()
    for algo_path in os.listdir(env_path):
        if algo_path == "images":
            continue
        times[algo_path] = {"total_time": [], "cfg": []}
        for algo_iter in os.listdir(Path(env_path, algo_path)):
            if should_ignore(env_path, algo_path, algo_iter):
                continue
            log_file = Path(env_path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # extract (step, val) items from data
            times_xy = {"total_time": []}
            for d in data:
                if "total_time" in d:
                    times_xy["total_time"].append((d["global_steps"], d["total_time"]))
            # unpack the list of tuples to tuple of lists
            for k, v in times_xy.items():
                times_xy[k] = list(zip(*v))
            times[algo_path]["total_time"].append(times_xy["total_time"])
            times[algo_path]["cfg"].append(cfg)
    return times


def collect_data(env_path: str):
    import gym
    import gymnasium
    import torch
    import ddiffpg
    from ddiffpg.algo import alg_name_to_path
    from ddiffpg.utils.model_util import load_model
    from ddiffpg.utils.common import preprocess_cfg, load_class_from_path
    from ddiffpg.wrappers.d4rl_wrapper import D4RLEnvWrapper
    from ddiffpg.wrappers.pybullet_wrapper import PybulletEnvWrapper
    from ddiffpg.wrappers.mujoco_wrapper import MujocoEnvWrapper

    data = dict()
    for algo_path in os.listdir(env_path):
        if algo_path == "images":
            continue
        data[algo_path] = {"data": [], "cfg": []}
        for algo_iter in os.listdir(Path(env_path, algo_path)):
            if should_ignore_data(env_path, algo_path, algo_iter):
                continue
            config_file = Path(env_path, algo_path, algo_iter, ".hydra/config.yaml")
            cfg = OmegaConf.load(config_file)
            cfg = preprocess_cfg(cfg, if_ddiffpg=False, if_transformer=False)
            cfg.artifact = (
                Path(config_file).resolve().parent.parent.joinpath("models/model.pth")
            )
            cfg.num_envs = 1

            if "antmaze" in cfg.env.name:
                env = gym.make(
                    cfg.env.name,
                    reward_type=cfg.env.reward_type,
                    random_init=cfg.env.random_init,
                )
                episode_len = env._max_episode_steps
                cfg.env.env_kwargs = env.env.env.spec.kwargs
                env = D4RLEnvWrapper(
                    gym.vector.make(
                        cfg.env.name,
                        reward_type=cfg.env.reward_type,
                        num_envs=cfg.num_envs,
                        random_init=cfg.env.random_init,
                        render_mode="rgb_array",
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
                        render_mode="rgb_array",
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
                        render_mode="rgb_array",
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

            actor = agent.actor
            obs, obs_hist = env.reset()
            obs = obs["observation"]

            traj_states = []
            traj_states.append(
                obs[0, obs_data_range[0] : obs_data_range[1]].cpu().numpy()
            )
            dones = torch.zeros(cfg.num_envs, device=obs.device)
            while not dones:
                action = actor(obs, obs_hist).detach()
                obs, _, dones, obs_hist, _ = env.step(action)
                obs = obs["observation"]
                # traj_states.append(action.cpu().numpy()[0])
                if not dones:
                    traj_states.append(
                        obs[0, obs_data_range[0] : obs_data_range[1]].cpu().numpy()
                    )
            data[algo_path]["data"].append(np.stack(traj_states))
            data[algo_path]["cfg"].append(cfg)
    return data


def single_env_plots(args):
    Path(args.env_path, "images").mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(22, 10))
    for _algo_path, r in parse_returns(args.env_path).items():
        xe, ye, xt, yt = [], [], [], []
        xe_h, ye_h, xt_h, yt_h = [], [], [], []
        ye_mean, ye_std, yt_mean, yt_std = [], [], [], []
        ye_h_mean, ye_h_std, yt_h_mean, yt_h_std = [], [], [], []
        env_name: str = ""
        algo_name: str = ""
        for idx, cfg in enumerate(r["cfg"]):
            env_name = cfg.env.name
            algo_name = cfg.algo.name
            x, y = r["eval"][idx]
            if cfg.use_obs_history:
                xe_h.append(np.array(x))
                ye_h.append(np.array(y))
            else:
                xe.append(np.array(x))
                ye.append(np.array(y))
            x, y = r["train"][idx]
            if cfg.use_obs_history:
                xt_h.append(np.array(x))
                yt_h.append(np.array(y))
            else:
                xt.append(np.array(x))
                yt.append(np.array(y))

        if not args.split:
            xe, (ye_mean, ye_std) = to_axes(
                xe,
                ye,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )
            xt, (yt_mean, yt_std) = to_axes(
                xt,
                yt,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )
            xe_h, (ye_h_mean, ye_h_std) = to_axes(
                xe_h,
                ye_h,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )
            xt_h, (yt_h_mean, yt_h_std) = to_axes(
                xt_h,
                yt_h,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )

            print(f"\t{algo_name}")
            print(f"eval  -> x:   {xe.shape}, y:   {ye_mean.shape}, seeds: {len(ye)}")
            print(
                f"eval  -> x_h: {xe_h.shape}, y_h: {ye_h_mean.shape}, seeds: {len(ye_h)}"
            )
            print(f"train -> x:   {xt.shape}, y:   {yt_mean.shape}, seeds: {len(yt)}")
            print(
                f"train -> x_h: {xt_h.shape}, y_h: {yt_h_mean.shape}, seeds: {len(yt_h)}"
            )

        # prepare figure subplots for available data
        color = colors[algo_names.index(algo_name)]
        plt.subplot(2, 1, 1)
        if args.split:
            for i, _ in enumerate(ye):
                plt.plot(
                    xe[i],
                    ye[i],
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
            for i, _ in enumerate(ye_h):
                plt.plot(
                    xe_h[i],
                    ye_h[i],
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
        else:
            if (len(xe) != 0) and (len(ye_mean) != 0) and (len(ye_std) != 0):
                plt.plot(
                    xe,
                    ye_mean,
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
                plt.fill_between(
                    xe,
                    ye_mean - ye_std,
                    ye_mean + ye_std,
                    color=color["nh"],
                    alpha=alpha,
                )
            if (len(xe_h) != 0) and (len(ye_h_mean) != 0) and (len(ye_h_std) != 0):
                plt.plot(
                    xe_h,
                    ye_h_mean,
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
                plt.fill_between(
                    xe_h,
                    ye_h_mean - ye_h_std,
                    ye_h_mean + ye_h_std,
                    color=color["h"],
                    alpha=alpha,
                )
        plt.title(f"{env_name}: Average Eval Return From Env Batch")
        plt.subplot(2, 1, 2)
        if args.split:
            for i, _ in enumerate(yt):
                plt.plot(
                    xt[i],
                    yt[i],
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
            for i, _ in enumerate(yt_h):
                plt.plot(
                    xt_h[i],
                    yt_h[i],
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
        else:
            if (len(xt) != 0) and (len(yt_mean) != 0) and (len(yt_std) != 0):
                plt.plot(
                    xt,
                    yt_mean,
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
                plt.fill_between(
                    xt,
                    yt_mean - yt_std,
                    yt_mean + yt_std,
                    color=color["nh"],
                    alpha=alpha,
                )
            if (len(xt_h) != 0) and (len(yt_h_mean) != 0) and (len(yt_h_std) != 0):
                plt.plot(
                    xt_h,
                    yt_h_mean,
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
                plt.fill_between(
                    xt_h,
                    yt_h_mean - yt_h_std,
                    yt_h_mean + yt_h_std,
                    color=color["h"],
                    alpha=alpha,
                )
        plt.title(f"{env_name}: Average Train Return From Env Batch")

    plt.subplot(2, 1, 1)
    if args.split:
        plt.grid(True, which="both", axis="both")
    else:
        plt.grid(True, which="both", axis="x")
        plt.grid(True, which="major", axis="y")
        plt.xlim(left=0)
        plt.ylim(0, 1)
        plt.legend()
    plt.minorticks_on()
    plt.ylabel("Average Return")
    plt.subplot(2, 1, 2)
    if args.split:
        plt.grid(True, which="both", axis="both")
    else:
        plt.grid(True, which="both", axis="x")
        plt.grid(True, which="major", axis="y")
        plt.xlim(left=0)
        plt.ylim(0, 1)
        plt.legend()
    plt.minorticks_on()
    plt.ylabel("Average Return")
    plt.xlabel("Training Steps")

    # save the figure to file
    figure_file = Path(
        args.env_path,
        "images",
        f"algo_stats{'_split' if args.split else ''}.{file_format}",
    )
    fig.savefig(figure_file.as_posix(), format=file_format)
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def multi_env_plots(args):
    Path(path_prefix, "images").mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(22, 10))
    gs = fig.add_gridspec(2, 3)
    ax = gs.subplots(sharey="all")
    axins = [None for _ in range(len(env_axes))]
    for env in detail_envs:
        axins[env_names.index(env)] = inset_axes(
            ax[env_axes[env_names.index(env)]],
            width="45%",
            height=axin_heights[env_names.index(env)],
            loc="lower right",
        )
        ax[env_axes[env_names.index(env)]].add_patch(
            Rectangle(
                (3e6 - step_detail_range, reward_detail_chunk[env_names.index(env)][0]),
                step_detail_range,
                reward_detail_chunk[env_names.index(env)][1]
                - reward_detail_chunk[env_names.index(env)][0],
                ls="--",
                ec="c",
                fc="none",
                linewidth=linewidth,
                zorder=3,
            )
        )
    num_envs: int = 0
    for env_path in env_paths:
        for _algo_path, r in parse_returns(env_path).items():
            xe, ye = [], []
            xe_h, ye_h = [], []
            ye_mean, ye_std = [], []
            ye_h_mean, ye_h_std = [], []
            env_name: str = ""
            algo_name: str = ""
            for idx, cfg in enumerate(r["cfg"]):
                env_name = cfg.env.name
                algo_name = cfg.algo.name
                num_envs = cfg.eval_num_envs
                x, y = r["eval"][idx]
                if cfg.use_obs_history:
                    xe_h.append(np.array(x))
                    ye_h.append(np.array(y))
                else:
                    xe.append(np.array(x))
                    ye.append(np.array(y))

            xe, (ye_mean, ye_std) = to_axes(
                xe,
                ye,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )
            xe_h, (ye_h_mean, ye_h_std) = to_axes(
                xe_h,
                ye_h,
                step_scales[env_names.index(env_name)] if not args.split else 1,
                std_scale,
                ret_maxes[env_names.index(env_name)],
            )

            if env_name and algo_name:
                print(f"\t{env_name}: {algo_name}")
                print(
                    f"eval  -> x:   {xe.shape}, y:   {ye_mean.shape}, seeds: {len(ye)}"
                )
                print(
                    f"eval  -> x_h: {xe_h.shape}, y_h: {ye_h_mean.shape}, seeds: {len(ye_h)}"
                )

            label_h_asterisk = (
                "*"
                if algo_name == "TD3"
                and env_name
                in ["antmaze-v1", "antmaze-v2", "PandaCabinet", "PandaDrawerMulti"]
                else ""
            )
            label_asterisk = (
                "*"
                if algo_name == "TD3"
                and env_name in ["PandaCabinet", "PandaDrawerMulti"]
                else ""
            )

            ignore_color = "grey"

            # prepare figure subplots for available data
            color = colors[algo_names.index(algo_name)]
            if (len(xe) != 0) and (len(ye_mean) != 0) and (len(ye_std) != 0):
                ax[env_axes[env_names.index(env_name)]].plot(
                    xe,
                    ye_mean,
                    label=algo_name + net_name["nh"] + label_asterisk,
                    linestyle="--",
                    color=color["nh"] if "ignore" not in _algo_path else ignore_color,
                    linewidth=linewidth,
                )
                ste = (ye_std / np.sqrt(len(ye))) * 1.96
                ax[env_axes[env_names.index(env_name)]].fill_between(
                    xe,
                    ye_mean - ye_std,
                    ye_mean + ye_std,
                    color=color["nh"] if "ignore" not in _algo_path else ignore_color,
                    alpha=alpha,
                )
                if axins[env_names.index(env_name)] is not None:
                    axins[env_names.index(env_name)].plot(
                        xe,
                        ye_mean,
                        linestyle="--",
                        color=color["nh"]
                        if "ignore" not in _algo_path
                        else ignore_color,
                        linewidth=linewidth,
                    )
                    axins[env_names.index(env_name)].fill_between(
                        xe,
                        ye_mean - ye_std,
                        ye_mean + ye_std,
                        color=color["nh"]
                        if "ignore" not in _algo_path
                        else ignore_color,
                        alpha=alpha,
                    )
            if (len(xe_h) != 0) and (len(ye_h_mean) != 0) and (len(ye_h_std) != 0):
                ax[env_axes[env_names.index(env_name)]].plot(
                    xe_h,
                    ye_h_mean,
                    label=algo_name + net_name["h"] + label_h_asterisk,
                    linestyle="-",
                    color=color["h"] if "ignore" not in _algo_path else ignore_color,
                    linewidth=linewidth,
                )
                ste = (ye_h_std / np.sqrt(len(ye_h))) * 1.96
                ax[env_axes[env_names.index(env_name)]].fill_between(
                    xe_h,
                    ye_h_mean - ye_h_std,
                    ye_h_mean + ye_h_std,
                    color=color["h"] if "ignore" not in _algo_path else ignore_color,
                    alpha=alpha,
                )
                if axins[env_names.index(env_name)] is not None:
                    axins[env_names.index(env_name)].plot(
                        xe_h,
                        ye_h_mean,
                        linestyle="-",
                        color=color["h"]
                        if "ignore" not in _algo_path
                        else ignore_color,
                        linewidth=linewidth,
                    )
                    axins[env_names.index(env_name)].fill_between(
                        xe_h,
                        ye_h_mean - ye_h_std,
                        ye_h_mean + ye_h_std,
                        color=color["h"]
                        if "ignore" not in _algo_path
                        else ignore_color,
                        alpha=alpha,
                    )
            if env_name:
                ax[env_axes[env_names.index(env_name)]].set_title(
                    f"{env_name} {reward_types[env_names.index(env_name)]}",
                    fontsize=fontsize,
                )

    fig.suptitle(
        rf"Evaluation Returns ($\mu\pm{std_scale}\sigma$ from 13 random seed sets with batches of {num_envs} vectorized environments)",
        fontsize=fontsize,
    )
    for x in ax.flat:
        leg = x.legend(borderpad=0.05, labelspacing=0.2, fontsize=fontsize * 0.75)
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * 1.25)
        x.grid(True, which="both", axis="x")
        x.grid(True, which="major", axis="y")
        x.set_xlim(left=0)
        x.set_ylim(0, 1)
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize)
        x.tick_params(axis="y", labelsize=fontsize)
        x.xaxis.set_major_formatter(EngFormatter())
    for i, x in enumerate(axins):
        if x is not None:
            x.tick_params(labelbottom=False)
            x.grid(True, which="both", axis="both")
            x.set_xlim(left=3e6 - step_detail_range, right=3e6)
            x.set_ylim(reward_detail_chunk[i])
            x.minorticks_on()
            x.tick_params(axis="y", labelsize=fontsize)
    ax[0, 0].set_ylabel("Scaled Average Return", fontsize=fontsize)
    ax[1, 0].set_ylabel("Scaled Average Return", fontsize=fontsize)
    ax[1, 0].set_xlabel("Training Steps", fontsize=fontsize)
    ax[1, 1].set_xlabel("Training Steps", fontsize=fontsize)
    ax[1, 2].set_xlabel("Training Steps", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(path_prefix, "images", f"all_stats.{file_format}")
    plt.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def single_env_grad_plots(args):
    Path(args.env_path, "images").mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(22, 22))
    for _algo_path, g in parse_grads(args.env_path).items():
        xa, ya, xc, yc, xd, yd = [], [], [], [], [], []
        xa_h, ya_h, xc_h, yc_h, xd_h, yd_h = [], [], [], [], [], []
        xma, yma = [], []
        xma_h, yma_h = [], []
        env_name: str = ""
        algo_name: str = ""
        for idx, cfg in enumerate(g["cfg"]):
            env_name = cfg.env.name
            algo_name = cfg.algo.name
            x, y = g["actor"][idx]
            if cfg.use_obs_history:
                xa_h.append(np.array(x))
                ya_h.append(np.array(y))
            else:
                xa.append(np.array(x))
                ya.append(np.array(y))
            x, y = g["critic"][idx]
            if cfg.use_obs_history:
                xc_h.append(np.array(x))
                yc_h.append(np.array(y))
            else:
                xc.append(np.array(x))
                yc.append(np.array(y))
            x, y = g["dynamic"][idx]
            if cfg.use_obs_history:
                xd_h.append(np.array(x))
                yd_h.append(np.array(y))
            else:
                xd.append(np.array(x))
                yd.append(np.array(y))
            x, y = g["mean_action"][idx]
            if cfg.use_obs_history:
                xma_h.append(np.array(x))
                yma_h.append(np.array(y))
            else:
                xma.append(np.array(x))
                yma.append(np.array(y))

        # prepare figure subplots for available data
        color = colors[algo_names.index(algo_name)]
        plt.subplot(4, 1, 1)
        for i, _ in enumerate(ya):
            plt.plot(
                xa[i],
                ya[i],
                label=algo_name + net_name["nh"],
                linestyle="--",
                color=color["nh"],
            )
        for i, _ in enumerate(ya_h):
            plt.plot(
                xa_h[i],
                ya_h[i],
                label=algo_name + net_name["h"],
                linestyle="-",
                color=color["h"],
            )
        plt.title(f"{env_name}: Average Actor Grad Norm From Env Batch")
        plt.subplot(4, 1, 2)
        for i, _ in enumerate(yc):
            plt.plot(
                xc[i],
                yc[i],
                label=algo_name + net_name["nh"],
                linestyle="--",
                color=color["nh"],
            )
        for i, _ in enumerate(yc_h):
            plt.plot(
                xc_h[i],
                yc_h[i],
                label=algo_name + net_name["h"],
                linestyle="-",
                color=color["h"],
            )
        plt.title(f"{env_name}: Average Critic Grad Norm From Env Batch")
        plt.subplot(4, 1, 3)
        for i, _ in enumerate(yd):
            plt.plot(
                xd[i],
                yd[i],
                label=algo_name + net_name["nh"],
                linestyle="--",
                color=color["nh"],
            )
        for i, _ in enumerate(yd_h):
            plt.plot(
                xd_h[i],
                yd_h[i],
                label=algo_name + net_name["h"],
                linestyle="-",
                color=color["h"],
            )
        plt.title(f"{env_name}: Average Dynamic Grad Norm From Env Batch")
        plt.subplot(4, 1, 4)
        for i, _ in enumerate(yma):
            plt.plot(
                xma[i],
                yma[i],
                label=algo_name + net_name["nh"],
                linestyle="--",
                color=color["nh"],
            )
        for i, _ in enumerate(yma_h):
            plt.plot(
                xma_h[i],
                yma_h[i],
                label=algo_name + net_name["h"],
                linestyle="-",
                color=color["h"],
            )
        plt.title(f"{env_name}: Average Action From Env Batch")

    ylims = (-0.00001, 0.001)
    plt.subplot(4, 1, 1)
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.ylim(ylims)
    plt.ylabel("Average Grad Norm")
    plt.subplot(4, 1, 2)
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.ylim(ylims)
    plt.ylabel("Average Grad Norm")
    plt.subplot(4, 1, 3)
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.ylim(ylims)
    plt.ylabel("Average Grad Norm")
    plt.subplot(4, 1, 4)
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.ylabel("Average Action")
    plt.xlabel("Training Steps")

    # save the figure to file
    figure_file = Path(args.env_path, "images", f"algo_grads_split.{file_format}")
    fig.savefig(figure_file.as_posix(), format=file_format)
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def single_env_time_plots(args):
    Path(args.env_path, "images").mkdir(parents=True, exist_ok=True)
    fig = plt.figure()
    for _algo_path, t in parse_times(args.env_path).items():
        xt, yt = [], []
        xt_h, yt_h = [], []
        yt_mean, yt_std = [], []
        yt_h_mean, yt_h_std = [], []
        env_name: str = ""
        algo_name: str = ""
        for idx, cfg in enumerate(t["cfg"]):
            env_name = cfg.env.name
            algo_name = cfg.algo.name
            x, y = t["total_time"][idx]
            if cfg.use_obs_history:
                xt_h.append(np.array(x))
                yt_h.append(np.array(y))
            else:
                xt.append(np.array(x))
                yt.append(np.array(y))

        if not args.split:
            xt, (yt_mean, yt_std) = to_axes(xt, yt, ret_max=60 * 60)
            xt_h, (yt_h_mean, yt_h_std) = to_axes(xt_h, yt_h, ret_max=60 * 60)

            print(f"\t{algo_name}")
            print(f"train -> x:   {xt.shape}, y:   {yt_mean.shape}, seeds: {len(yt)}")
            print(
                f"train -> x_h: {xt_h.shape}, y_h: {yt_h_mean.shape}, seeds: {len(yt_h)}"
            )

        # prepare figure subplots for available data
        color = colors[algo_names.index(algo_name)]
        if args.split:
            for i, _ in enumerate(yt):
                plt.plot(
                    xt[i],
                    yt[i],
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
            for i, _ in enumerate(yt_h):
                plt.plot(
                    xt_h[i],
                    yt_h[i],
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
        else:
            if (len(xt) != 0) and (len(yt_mean) != 0) and (len(yt_std) != 0):
                plt.plot(
                    xt,
                    yt_mean,
                    label=algo_name + net_name["nh"],
                    linestyle="--",
                    color=color["nh"],
                )
                plt.fill_between(
                    xt,
                    yt_mean - yt_std,
                    yt_mean + yt_std,
                    color=color["nh"],
                    alpha=alpha,
                )
            if (len(xt_h) != 0) and (len(yt_h_mean) != 0) and (len(yt_h_std) != 0):
                plt.plot(
                    xt_h,
                    yt_h_mean,
                    label=algo_name + net_name["h"],
                    linestyle="-",
                    color=color["h"],
                )
                plt.fill_between(
                    xt_h,
                    yt_h_mean - yt_h_std,
                    yt_h_mean + yt_h_std,
                    color=color["h"],
                    alpha=alpha,
                )
        plt.title(f"{env_name}: Total Time From Env Batch")

    if not args.split:
        plt.legend()
    plt.grid(True, which="both", axis="both")
    plt.ylim(bottom=0)
    plt.xlim(left=0)
    plt.minorticks_on()
    plt.ylabel("Total Time [hours]")
    plt.xlabel("Training Steps")

    # save the figure to file
    figure_file = Path(
        args.env_path,
        "images",
        f"algo_times{'_split' if args.split else ''}.{file_format}",
    )
    fig.savefig(figure_file.as_posix(), format=file_format)
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def single_env_data_plots(args):
    Path(args.env_path, "images").mkdir(parents=True, exist_ok=True)
    # fig = plt.figure(figsize=(22, 22))
    fig = plt.figure()
    ax = fig.add_subplot(projection="3d")
    # ax.view_init(elev=20, azim=-126, roll=0)
    ax.view_init(elev=23, azim=152, roll=0)
    # ax.view_init(elev=90, azim=-90, roll=0)
    for _algo_path, d in collect_data(args.env_path).items():
        data, data_h = [], []
        env_name: str = ""
        algo_name: str = ""
        seed, seed_h = [], []
        for idx, cfg in enumerate(d["cfg"]):
            env_name = cfg.env.name
            algo_name = cfg.algo.name
            if cfg.use_obs_history:
                # data_h.append(np.array(d["data"][idx]))
                # seed_h.append(cfg.seed)
                if not data_h:
                    data_h.append(np.array(d["data"][idx]))
                    seed_h.append(cfg.seed)
                if data_h and len(d["data"][idx]) < len(data_h[0]):
                    data_h[0] = np.array(d["data"][idx])
                    seed_h[0] = cfg.seed
            else:
                # data.append(np.array(d["data"][idx]))
                # seed.append(cfg.seed)
                if not data:
                    data.append(np.array(d["data"][idx]))
                    seed.append(cfg.seed)
                if data and len(d["data"][idx]) < len(data[0]):
                    data[0] = np.array(d["data"][idx])
                    seed[0] = cfg.seed
        # data = data[0:1]
        # data_h = data_h[0:1]

        if algo_name:
            print(f"\t{algo_name}")
            print(f"play -> data:   {[d.shape for d in data]}, seeds: {len(data)}")
            print(f"play -> data_h: {[d.shape for d in data_h]}, seeds: {len(data_h)}")

        # prepare figure subplots for available data
        color = colors[algo_names.index(algo_name)]
        for i, _ in enumerate(data):
            ax.plot(
                # range(len(data[i][:, 0])),
                data[i][:, 0],
                data[i][:, 1],
                data[i][:, 2],
                label=algo_name + net_name["nh"],
                linestyle="--",
                color=color["nh"],
                linewidth=linewidth,
            )
        for i, _ in enumerate(data_h):
            ax.plot(
                # range(len(data_h[i][:, 0])),
                data_h[i][:, 0],
                data_h[i][:, 1],
                data_h[i][:, 2],
                label=algo_name + net_name["h"],
                linestyle="-",
                color=color["h"],
                linewidth=linewidth,
            )
        ax.set_title(f"{env_name}: End-Effector Position", fontsize=fontsize)

    # if not args.split:
    leg = ax.legend(borderpad=0.05, labelspacing=0.2, fontsize=fontsize * 0.75)
    for leg_line in leg.get_lines():
        leg_line.set_linewidth(linewidth * 1.25)
    ax.grid(True, which="both", axis="both")
    ax.minorticks_on()
    ax.tick_params(axis="x", labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.tick_params(axis="z", labelsize=fontsize)
    ax.set_ylabel("Y [m]", fontsize=fontsize)
    ax.set_xlabel("X [m]", fontsize=fontsize)
    ax.set_zlabel("Z [m]", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(args.env_path, "images", f"play_data.{file_format}")
    plt.tight_layout()
    fig.savefig(
        figure_file.as_posix(), format=file_format, bbox_inches="tight", pad_inches=0.25
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env-path", type=str, default="")
    parser.add_argument("--show", action="store_true", default=False)
    parser.add_argument("--split", action="store_true", default=False)
    parser.add_argument("--grads", action="store_true", default=False)
    parser.add_argument("--times", action="store_true", default=False)
    args = parser.parse_args()

    algo_names = [
        "SAC",
        "TD3",
        "DIPO",
        "DDiffPG",
        "DiffQ",
        "ConsistAC",
        "TDIPO",
        "DTDiffPG",
        "",
    ]
    colors = [
        {"h": "tab:blue", "nh": "tab:orange"},
        {"h": "tab:green", "nh": "tab:red"},
        {"h": "tab:purple", "nh": "tab:brown"},
        {"h": "tab:pink", "nh": "tab:grey"},
        {"h": "tab:olive", "nh": "tab:cyan"},
        {"h": "lime", "nh": "aqua"},
        {"h": "yellow", "nh": "greenyellow"},
        {"h": "black", "nh": "tomato"},
        {"h": "", "nh": ""},
    ]

    net_name = {"h": " (MLP+LTT)", "nh": " (MLP)"}

    env_names = [
        "antmaze-v1",
        "antmaze-v2",
        "PandaCabinet",
        "PandaDrawerMulti",
        "Ant-v4",
        "Humanoid-v4",
        "",
    ]
    step_scales = [0.75, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0]
    # NOTE: Humanoid env does not have defined max reward, so here it is only a rough estimate based on results.
    ret_maxes = [10, 10, 10, 10, 6000, 6000, 1]
    std_scale: float = 0.3

    path_prefix = (
        Path(__file__).parent.as_posix().rstrip(os.path.basename(__file__))
        + "outputs/icra/"
    )
    env_paths = [
        path_prefix + "panda_cabinet",
        path_prefix + "panda_drawer",
        path_prefix + "antmaze1",
        path_prefix + "antmaze2",
        path_prefix + "ant",
        path_prefix + "humanoid",
    ]
    env_axes = [(0, 1), (1, 1), (0, 0), (1, 0), (0, 2), (1, 2)]
    reward_types = [
        f"(goal-aware, sparse, max {ret_maxes[0]})",
        f"(goal-aware, sparse, max {ret_maxes[1]})",
        f"(goal-aware, sparse, max {ret_maxes[2]})",
        f"(goal-aware, sparse, max {ret_maxes[3]})",
        f"(dense, max {ret_maxes[4]})",
        f"(dense, max {ret_maxes[5]})",
        "",
    ]

    linewidth: float = 2.0
    alpha: float = 0.2
    fontsize: int = 15
    file_format: str = "png"

    detail_envs = ["Ant-v4", "Humanoid-v4"]
    step_detail_range: float = 0.5e6
    reward_detail_chunk = [(), (), (), (), (0.59, 0.82), (0.65, 0.87)]
    axin_heights = ["", "", "", "", "49%", "40%"]

    obs_data_range: Tuple[int, int] = (0, 3)
    # obs_data_range: Tuple[int, int] = (0, 1)

    if args.env_path:
        if args.grads:
            single_env_grad_plots(args)
        elif args.times:
            single_env_time_plots(args)
        else:
            # single_env_plots(args)
            single_env_data_plots(args)
    else:
        multi_env_plots(args)
    if args.show:
        plt.show()

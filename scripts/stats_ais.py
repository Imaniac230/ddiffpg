import json
import os
import humanize
from loguru import logger
from omegaconf import OmegaConf
from pathlib import Path
from typing import List, Tuple, Optional
from copy import deepcopy
import numpy as np

from ddiffpg import force_pip_installed_matplotlib

force_pip_installed_matplotlib()

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import EngFormatter  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402
import seaborn as sns


sns.set_theme()


def ema(data: np.ndarray, beta: float) -> np.ndarray:
    # from scipy.signal import lfilter

    # # shifted initial data points
    # return lfilter([1 - beta], [1, -beta], data, axis=-1, zi=data[:, [0]])[0]
    for t in range(1, data.shape[1]):
        data[:, t] = (1 - beta) * data[:, t] + beta * data[:, t - 1]
    return data


def sma(data: np.ndarray, window: int) -> np.ndarray:
    # from scipy.ndimage import uniform_filter1d

    # # shifted initial data points
    # return uniform_filter1d(data, size=window, axis=-1, mode="nearest", origin=1)
    cumsum = np.cumsum(np.insert(data, 0, 0, axis=-1), axis=-1)
    sma_valid = (cumsum[:, window:] - cumsum[:, :-window]) / window
    padding = np.repeat(sma_valid[:, 0][:, np.newaxis], window - 1, axis=-1)
    return np.concatenate((padding, sma_valid), axis=-1)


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
    y_div: int = 1,
    ema_beta: Optional[float] = None,
    sma_window: Optional[int] = None,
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
        if ema_beta is not None:
            y = ema(y, ema_beta)
        elif sma_window is not None:
            step = np.average(x[1:] - x[:-1])
            y = sma(y, round(max(sma_window, step) / step))
        y_mean = y.mean(axis=0)
        y_std = y.std(axis=0)
        y_mean = y_mean[0 : int(round(step_scale * len(y_mean)))]
        y_std = y_std[0 : int(round(step_scale * len(y_std)))]
        y_mean /= y_div
        y_std /= y_div
        y_std *= std_scale
    else:
        y_mean = y_std = np.array(y)

    return x, (y_mean, y_std)


def should_ignore(algo_path: str, algo_iter: str) -> bool:
    if ("ignore" in algo_path) or ("ignore" in algo_iter):
        return True
    if "distribq" in algo_iter:
        return True
    if "utd8" in algo_iter:
        return True
    if ("tdipo" in algo_path) and ("noisestd04_targethor1" not in algo_iter):
        return True
    if ("dtdiffpg" in algo_path) and (
        ("noisestd" in algo_iter) or ("targethor1" not in algo_iter)
    ):
        return True
    if "updaterate8" in algo_iter:
        return True
    return False


def parse_returns(path: str):
    returns = dict()
    paths = os.listdir(path)
    paths.remove("images")
    paths.sort(key=lambda n: np.char.lower(algo_names).tolist().index(n), reverse=True)
    for algo_path in paths:
        returns[algo_path] = {"eval": [], "train": [], "cfg": []}
        for algo_iter in os.listdir(Path(path, algo_path)):
            if should_ignore(algo_path, algo_iter):
                continue
            log_file = Path(path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # the train script performs a customized per-env reconfiguration of max_step,
            # so we won't have the actually used value stored in the config file
            cfg.max_step = 6000000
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


def parse_grads(path: str):
    grads = dict()
    paths = os.listdir(path)
    paths.remove("images")
    paths.sort(key=lambda n: np.char.lower(algo_names).tolist().index(n), reverse=True)
    for algo_path in paths:
        grads[algo_path] = {
            "actor": [],
            "critic": [],
            "dynamic": [],
            "embedding": [],
            "cfg": [],
        }
        for algo_iter in os.listdir(Path(path, algo_path)):
            if should_ignore(algo_path, algo_iter):
                continue
            log_file = Path(path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # the train script performs a customized per-env reconfiguration of max_step,
            # so we won't have the actually used value stored in the config file
            cfg.max_step = 6000000
            # extract (step, val) items from data
            grads_xy = {
                "actor": [],
                "critic": [],
                "dynamic": [],
                "embedding": [],
            }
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
                if "train/embedding_grad" in d:
                    grads_xy["embedding"].append(
                        (d["global_steps"], d["train/embedding_grad"])
                    )
            # unpack the list of tuples to tuple of lists
            for k, v in grads_xy.items():
                grads_xy[k] = list(zip(*v))
            grads[algo_path]["actor"].append(grads_xy["actor"])
            grads[algo_path]["critic"].append(grads_xy["critic"])
            grads[algo_path]["dynamic"].append(grads_xy["dynamic"])
            grads[algo_path]["embedding"].append(grads_xy["embedding"])
            grads[algo_path]["cfg"].append(cfg)
    return grads


def parse_times(path: str):
    times = dict()
    paths = os.listdir(path)
    paths.remove("images")
    paths.sort(key=lambda n: np.char.lower(algo_names).tolist().index(n), reverse=True)
    for algo_path in paths:
        times[algo_path] = {"total_time": [], "cfg": []}
        for algo_iter in os.listdir(Path(path, algo_path)):
            if should_ignore(algo_path, algo_iter):
                continue
            log_file = Path(path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # the train script performs a customized per-env reconfiguration of max_step,
            # so we won't have the actually used value stored in the config file
            cfg.max_step = 6000000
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


def parse_actions(path: str):
    actions = dict()
    paths = os.listdir(path)
    paths.remove("images")
    paths.sort(key=lambda n: np.char.lower(algo_names).tolist().index(n), reverse=True)
    for algo_path in paths:
        actions[algo_path] = {"mean_action": [], "cfg": []}
        for algo_iter in os.listdir(Path(path, algo_path)):
            if should_ignore(algo_path, algo_iter):
                continue
            log_file = Path(path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # the train script performs a customized per-env reconfiguration of max_step,
            # so we won't have the actually used value stored in the config file
            cfg.max_step = 6000000
            # extract (step, val) items from data
            actions_xy = {"mean_action": []}
            for d in data:
                if "train/mean_action" in d:
                    actions_xy["mean_action"].append(
                        (d["global_steps"], d["train/mean_action"])
                    )
            # unpack the list of tuples to tuple of lists
            for k, v in actions_xy.items():
                actions_xy[k] = list(zip(*v))
            actions[algo_path]["mean_action"].append(actions_xy["mean_action"])
            actions[algo_path]["cfg"].append(cfg)
    return actions


def parse_lengths(path: str):
    lengths = dict()
    paths = os.listdir(path)
    paths.remove("images")
    paths.sort(key=lambda n: np.char.lower(algo_names).tolist().index(n), reverse=True)
    for algo_path in paths:
        lengths[algo_path] = {"eval": [], "train": [], "cfg": []}
        for algo_iter in os.listdir(Path(path, algo_path)):
            if should_ignore(algo_path, algo_iter):
                continue
            log_file = Path(path, algo_path, algo_iter, "stats/stats.jsonl")
            with open(log_file, "r") as f:
                data = f.readlines()
            data = [json.loads(line) for line in data]
            cfg = OmegaConf.load(
                Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
            )
            # the train script performs a customized per-env reconfiguration of max_step,
            # so we won't have the actually used value stored in the config file
            cfg.max_step = 6000000
            # extract (step, val) items from data
            lengths_xy = {"eval": [], "train": []}
            for d in data:
                if "eval/episode_length" in d:
                    lengths_xy["eval"].append(
                        (d["global_steps"], d["eval/episode_length"])
                    )
                if "train/episode_length" in d:
                    lengths_xy["train"].append(
                        (d["global_steps"], d["train/episode_length"])
                    )
            # unpack the list of tuples to tuple of lists
            for k, v in lengths_xy.items():
                lengths_xy[k] = list(zip(*v))
            lengths[algo_path]["eval"].append(lengths_xy["eval"])
            lengths[algo_path]["train"].append(lengths_xy["train"])
            lengths[algo_path]["cfg"].append(cfg)
    return lengths


def plot(
    ax,
    x,
    y,
    y_mean,
    y_std,
    color: str,
    label: str,
    linewidth: float,
    split: bool,
    linestyle: str = "-",
):
    if split:
        for i, _ in enumerate(y):
            ax.plot(
                x[i],
                y[i],
                label=label,
                linestyle=linestyle,
                color=color,
                linewidth=linewidth,
            )
    else:
        if (len(x) != 0) and (len(y_mean) != 0) and (len(y_std) != 0):
            ax.plot(
                x,
                y_mean,
                label=label,
                linestyle=linestyle,
                color=color,
                linewidth=linewidth,
            )
            ax.fill_between(x, y_mean - y_std, y_mean + y_std, color=color, alpha=alpha)


def plot_equivalence_line(ax, x, linewidth: float):
    ylim = ax.get_ylim()
    ax.plot(
        [x, x],
        [(0.1 if ylim[0] > 0 else 10) * ylim[0], 10 * ylim[1]],
        color="k",
        linewidth=linewidth,
        linestyle=":",
    )
    ax.set_ylim(ylim)


def parse_and_plot(
    args,
    ax,
    data,
    data_type: str,
    std_scale: float,
    y_div: int,
    title_fontsize: float,
    linewidth: float,
    ema_beta: Optional[float],
    sma_window: Optional[int],
    full_title: bool = True,
) -> int:
    Path(args.path, "images").mkdir(parents=True, exist_ok=True)
    num_envs: int = 0
    num_seeds: int = 0
    env_name: str = ""
    for _algo_path, d in data:
        x_xattn, x_adaln, x_mlp, x_ltt = [], [], [], []
        y_xattn, y_adaln, y_mlp, y_ltt = [], [], [], []
        y_xattn_mean, y_adaln_mean, y_mlp_mean, y_ltt_mean = [], [], [], []
        y_xattn_std, y_adaln_std, y_mlp_std, y_ltt_std = [], [], [], []
        algo_name: str = ""
        equivalence_step: int = 0
        for idx, cfg in enumerate(d["cfg"]):
            # if cfg.env.name != args.env:
            #     continue
            algo_name = cfg.algo.name
            num_envs = cfg.eval_num_envs if data_type == "eval" else cfg.num_envs
            env_name = cfg.env.name
            if len(d[data_type][idx]) != 0:
                x, y = d[data_type][idx]
                if cfg.algo.name in algo_names[2:]:
                    if cfg.use_obs_history:
                        x_ltt.append(np.array(x))
                        y_ltt.append(np.array(y))
                    else:
                        x_mlp.append(np.array(x))
                        y_mlp.append(np.array(y))
                elif cfg.algo.adaptive_layer_norm:
                    x_adaln.append(np.array(x))
                    y_adaln.append(np.array(y))
                    equivalence_step = cfg.max_step / cfg.algo.horizon_len
                else:
                    x_xattn.append(np.array(x))
                    y_xattn.append(np.array(y))
                    equivalence_step = cfg.max_step / cfg.algo.horizon_len

        if algo_name in algo_names[2:]:
            if ((num_seeds != 0) and (num_seeds != len(y_ltt))) or (
                len(y_mlp) != len(y_ltt)
            ):
                logger.warning(
                    f"{algo_name}: Unequal number of seeds (last: {num_seeds}, mlp: {len(y_mlp)}, ltt: {len(y_ltt)}) !"
                )
            if num_seeds == 0:
                num_seeds = len(y_ltt)
        else:
            if ((num_seeds != 0) and (num_seeds != len(y_xattn))) or (
                len(y_xattn) != len(y_adaln)
            ):
                logger.warning(
                    f"{algo_name}: Unequal number of seeds (last: {num_seeds}, xattn: {len(y_xattn)}, adaln: {len(y_adaln)}) !"
                )
            if num_seeds == 0:
                num_seeds = len(y_xattn)

        if not args.split:
            x_xattn, (y_xattn_mean, y_xattn_std) = to_axes(
                x_xattn,
                y_xattn,
                std_scale=std_scale,
                y_div=y_div,
                ema_beta=ema_beta,
                sma_window=sma_window,
            )
            x_adaln, (y_adaln_mean, y_adaln_std) = to_axes(
                x_adaln,
                y_adaln,
                std_scale=std_scale,
                y_div=y_div,
                ema_beta=ema_beta,
                sma_window=sma_window,
            )
            x_mlp, (y_mlp_mean, y_mlp_std) = to_axes(
                x_mlp,
                y_mlp,
                std_scale=std_scale,
                y_div=y_div,
                ema_beta=ema_beta,
                sma_window=sma_window,
            )
            x_ltt, (y_ltt_mean, y_ltt_std) = to_axes(
                x_ltt,
                y_ltt,
                std_scale=std_scale,
                y_div=y_div,
                ema_beta=ema_beta,
                sma_window=sma_window,
            )

            if args.debug:
                print(f"\t{algo_name}")
                print(
                    f"{data_type} -> x_xattn: {x_xattn.shape}, y_xattn: {y_xattn_mean.shape}, seeds: {len(y_xattn)}"
                )
                print(
                    f"{data_type} -> x_adaln: {x_adaln.shape}, y_adaln: {y_adaln_mean.shape}, seeds: {len(y_adaln)}"
                )
                print(
                    f"{data_type} -> x_mlp:   {x_mlp.shape}, y_mlp:   {y_mlp_mean.shape}, seeds: {len(y_mlp)}"
                )
                print(
                    f"{data_type} -> x_ltt:   {x_ltt.shape}, y_ltt:   {y_ltt_mean.shape}, seeds: {len(y_ltt)}"
                )

        color = colors[algo_names.index(algo_name)]
        plot(
            ax=ax,
            x=x_ltt,
            y=y_ltt,
            y_mean=y_ltt_mean,
            y_std=y_ltt_std,
            color=color[0],
            label=algo_name + net_name["ltt"],
            linewidth=linewidth,
            split=args.split,
        )
        plot(
            ax=ax,
            x=x_mlp,
            y=y_mlp,
            y_mean=y_mlp_mean,
            y_std=y_mlp_std,
            color=color[1],
            label=algo_name + net_name["mlp"],
            linewidth=linewidth,
            split=args.split,
        )
        if equivalence_step != 0:
            plot_equivalence_line(ax=ax, x=equivalence_step, linewidth=linewidth)
        plot(
            ax=ax,
            x=x_xattn,
            y=y_xattn,
            y_mean=y_xattn_mean,
            y_std=y_xattn_std,
            color=color[0],
            label=algo_name + net_name["xattn"] + "1/8",
            linewidth=linewidth,
            split=args.split,
        )
        plot(
            ax=ax,
            x=x_adaln,
            y=y_adaln,
            y_mean=y_adaln_mean,
            y_std=y_adaln_std,
            color=color[1],
            label=algo_name + net_name["adaln"] + "1/8",
            linewidth=linewidth,
            split=args.split,
        )

    meta_str: str = ""
    if full_title:
        filter_str: str = ""
        if ema_beta is not None:
            filter_str = rf"EMA $\beta={ema_beta}$, "
        elif sma_window is not None:
            filter_str = rf"SMA window: {humanize.metric(sma_window)}, "
        meta_str = rf"{filter_str}$\mu\pm{std_scale}\sigma$, seeds: {num_seeds}" + "\n"
    ax.set_title(
        f"{env_name}: {'Evaluation' if data_type == 'eval' else 'Training'}" + "\n"
        f"{meta_str}"
        f"batch environments: {num_envs}",
        fontsize=title_fontsize,
    )

    return num_seeds


def plot_returns(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    fig, ax = plt.subplots()
    parse_and_plot(
        args,
        ax,
        data=parse_returns(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=ema_beta,
        sma_window=sma_window,
    )
    if args.split:
        ax.grid(True, which="both", axis="both")
    else:
        ax.grid(True, which="both", axis="x")
        ax.grid(True, which="major", axis="y")
        ax.set_xlim(left=0)
        # ax.set_ylim(0, 1)
        leg = ax.legend(
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            loc="lower right",
            ncol=2,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * 1.25)
    ax.minorticks_on()
    ax.tick_params(axis="x", labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.set_ylabel("Return", fontsize=fontsize)
    ax.set_xlabel("Exploration Steps", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_returns{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_grads(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    fig, ax = plt.subplots(4, 1, figsize=(22, 22))
    data = parse_grads(path).items()
    parse_and_plot(
        args,
        ax[0],
        data=data,
        data_type="actor",
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=None,
        sma_window=None,
    )
    parse_and_plot(
        args,
        ax[1],
        data=data,
        data_type="critic",
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=None,
        sma_window=None,
    )
    parse_and_plot(
        args,
        ax[2],
        data=data,
        data_type="dynamic",
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=None,
        sma_window=None,
    )
    parse_and_plot(
        args,
        ax[3],
        data=data,
        data_type="embedding",
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=None,
        sma_window=None,
    )

    ylims = (-0.00001, 0.2)
    for x in ax.flat:
        if args.split:
            x.grid(True, which="both", axis="both")
            x.set_ylim(ylims)
        else:
            x.grid(True, which="both", axis="x")
            x.grid(True, which="major", axis="y")
            x.set_xlim(left=0)
            x.set_ylim(ylims)
            leg = x.legend(
                borderpad=0.05,
                labelspacing=0.2,
                fontsize=fontsize * 0.75,
                columnspacing=0.2,
                handletextpad=0.2,
                ncol=2,
            )
            for leg_line in leg.get_lines():
                leg_line.set_linewidth(linewidth * 1.25)
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize)
        x.tick_params(axis="y", labelsize=fontsize)
        x.xaxis.set_major_formatter(EngFormatter())
    ax[0].set_ylabel("Actor Grad Norm", fontsize=fontsize)
    ax[1].set_ylabel("Critic Grad Norm", fontsize=fontsize)
    ax[2].set_ylabel("Dynamic Grad Norm", fontsize=fontsize)
    ax[3].set_ylabel("Embedding Grad Norm", fontsize=fontsize)
    ax[-1].set_xlabel("Exploration Steps", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_grads{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_times(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    fontsize_scale: float = 1.3
    linewidth_scale: float = 1.3
    fig, ax = plt.subplots()
    parse_and_plot(
        args,
        ax,
        data=parse_times(path).items(),
        data_type="total_time",
        std_scale=std_scale,
        y_div=60 * 60,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=None,
        sma_window=None,
    )
    if args.split:
        ax.grid(True, which="both", axis="both")
    else:
        ax.grid(True, which="both", axis="x")
        ax.grid(True, which="major", axis="y")
        ax.set_ylim(bottom=0)
        ax.set_xlim(left=0)
        leg = ax.legend(
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * fontsize_scale * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            loc="upper left",
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax.minorticks_on()
    ax.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
    ax.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.set_ylabel("Total Time [hours]", fontsize=fontsize * fontsize_scale)
    ax.set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_times{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_actions(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    fig, ax = plt.subplots()
    parse_and_plot(
        args,
        ax,
        data=parse_actions(path).items(),
        data_type="mean_action",
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=ema_beta,
        sma_window=sma_window,
    )
    if args.split:
        ax.grid(True, which="both", axis="both")
    else:
        ax.grid(True, which="both", axis="x")
        ax.grid(True, which="major", axis="y")
        ax.set_xlim(left=0)
        leg = ax.legend(
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            ncol=2,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * 1.25)
    ax.minorticks_on()
    ax.tick_params(axis="x", labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.set_ylabel("Action", fontsize=fontsize)
    ax.set_xlabel("Exploration Steps", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_actions{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_lengths(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    fig, ax = plt.subplots()
    parse_and_plot(
        args,
        ax,
        data=parse_lengths(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize,
        linewidth=linewidth,
        ema_beta=ema_beta,
        sma_window=sma_window,
    )
    if args.split:
        ax.grid(True, which="both", axis="both")
    else:
        ax.grid(True, which="both", axis="x")
        ax.grid(True, which="major", axis="y")
        ax.set_xlim(left=0)
        leg = ax.legend(
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            ncol=2,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * 1.25)
    ax.minorticks_on()
    ax.tick_params(axis="x", labelsize=fontsize)
    ax.tick_params(axis="y", labelsize=fontsize)
    ax.xaxis.set_major_formatter(EngFormatter())
    ax.set_ylabel("Episode Length", fontsize=fontsize)
    ax.set_xlabel("Exploration Steps", fontsize=fontsize)

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_lengths{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_combined4(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    axes = {"returns": (0, 0), "actions": (0, 1), "lengths": (1, 0), "goals": (1, 1)}
    fontsize_scale: float = 1.8  # 1.4, 1.8
    linewidth_scale: float = 1.9  # 1.5, 1.9
    # 2.0, 2.5
    fig, ax = plt.subplots(
        2, 2, figsize=[sz * 2.5 for sz in plt.rcParams["figure.figsize"]]
    )
    ax[axes["goals"]].set_yscale("log")
    num_seeds: int = parse_and_plot(
        args,
        ax[axes["returns"]],
        data=parse_returns(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax[axes["actions"]],
        data=parse_actions(path).items(),
        data_type="mean_action",
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax[axes["lengths"]],
        data=parse_lengths(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    for x in ax.flat:
        if args.split:
            x.grid(True, which="both", axis="both")
        else:
            x.grid(True, which="both", axis="x")
            x.grid(True, which="major", axis="y")
            x.set_xlim(left=0)
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.xaxis.set_major_formatter(EngFormatter())
    if not args.split:
        leg = ax[axes["actions"]].legend(
            # handlelength=0.5,
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * fontsize_scale * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            loc="best",
            ncol=1,
            # bbox_to_anchor=(0.5, 0.0),
            # bbox_transform=fig.transFigure,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax[axes["returns"]].set_ylabel("Return", fontsize=fontsize * fontsize_scale)
    ax[axes["actions"]].set_ylabel("Action", fontsize=fontsize * fontsize_scale)
    ax[axes["lengths"]].set_ylabel("Episode Length", fontsize=fontsize * fontsize_scale)
    ax[axes["goals"]].set_ylabel("Successful Goals", fontsize=fontsize * fontsize_scale)
    ax[-1, 0].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)
    ax[-1, 1].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)

    # ax[axes["returns"]].set_ylim([-600, 750])

    filter_str: str = ""
    if ema_beta is not None:
        filter_str = rf"EMA $\beta={ema_beta}$, "
    elif sma_window is not None:
        filter_str = rf"SMA window: {humanize.metric(sma_window)}, "
    fig.suptitle(
        rf"{filter_str}$\mu\pm{std_scale}\sigma$, seeds: {num_seeds}",
        fontsize=fontsize * fontsize_scale,
    )

    # save the figure to file
    figure_file = Path(
        path, "images", f"algo_combined{'_split' if args.split else ''}.{file_format}"
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


def plot_combined2(args):
    path = args.path + "/" + env_paths[env_names.index(args.env)]
    axes = {"returns": 0, "actions": 1, "lengths": 0, "goals": 1}
    fontsize_scale: float = 1.0
    linewidth_scale: float = 1.0
    fig1, ax1 = plt.subplots(1, 2)
    fig2, ax2 = plt.subplots(1, 2)
    ax2[axes["goals"]].set_yscale("log")
    num_seeds: int = parse_and_plot(
        args,
        ax1[axes["returns"]],
        data=parse_returns(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax1[axes["actions"]],
        data=parse_actions(path).items(),
        data_type="mean_action",
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax2[axes["lengths"]],
        data=parse_lengths(path).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    for x in np.concatenate([ax1.flat, ax2.flat]):
        if args.split:
            x.grid(True, which="both", axis="both")
        else:
            x.grid(True, which="both", axis="x")
            x.grid(True, which="major", axis="y")
            x.set_xlim(left=0)
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.xaxis.set_major_formatter(EngFormatter())
    if not args.split:
        leg = ax2[axes["goals"]].legend(
            handlelength=0.5,
            borderpad=0.05,
            labelspacing=0.2,
            fontsize=fontsize * fontsize_scale * 0.75,
            columnspacing=0.2,
            handletextpad=0.2,
            loc="lower left",
            ncol=1,
            # bbox_to_anchor=(0.5, 0.0),
            # bbox_transform=fig.transFigure,
        )
        for leg_line in leg.get_lines():
            leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax1[axes["returns"]].set_ylabel("Return", fontsize=fontsize * fontsize_scale)
    ax1[axes["actions"]].set_ylabel("Action", fontsize=fontsize * fontsize_scale)
    ax2[axes["lengths"]].set_ylabel(
        "Episode Length", fontsize=fontsize * fontsize_scale
    )
    ax2[axes["goals"]].set_ylabel(
        "Successful Goals", fontsize=fontsize * fontsize_scale
    )
    ax2[0].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)
    ax2[1].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)

    ax1[axes["returns"]].set_ylim([-600, 750])

    filter_str: str = ""
    if ema_beta is not None:
        filter_str = rf"EMA $\beta={ema_beta}$, "
    elif sma_window is not None:
        filter_str = rf"SMA window: {humanize.metric(sma_window)}, "
    fig1.suptitle(
        rf"{filter_str}$\mu\pm{std_scale}\sigma$, seeds: {num_seeds}",
        fontsize=fontsize * fontsize_scale,
    )

    # save the figure to file
    figure_file1 = Path(
        path, "images", f"algo_combined{'_split' if args.split else ''}_a.{file_format}"
    )
    figure_file2 = Path(
        path, "images", f"algo_combined{'_split' if args.split else ''}_b.{file_format}"
    )
    fig1.tight_layout()
    fig2.tight_layout()
    fig1.savefig(
        fname=figure_file1.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    fig2.savefig(
        fname=figure_file2.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file1} and {figure_file2}")
    if not args.show:
        plt.close()


def plot_combined_envs(args):
    paths = [args.path + "/" + env_paths[env_names.index(env)] for env in args.envs]
    axes = {
        "returns0": (0, 0),
        "lengths0": (1, 0),
        "returns1": (0, 1),
        "lengths1": (1, 1),
    }
    fontsize_scale: float = 1.8  # 1.4, 1.8
    linewidth_scale: float = 1.9  # 1.5, 1.9
    # 2.0, 2.5
    fig, ax = plt.subplots(
        2, 2, figsize=[sz * 2.5 for sz in plt.rcParams["figure.figsize"]]
    )
    num_seeds: int = parse_and_plot(
        args,
        ax[axes["returns0"]],
        data=parse_returns(paths[0]).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax[axes["lengths0"]],
        data=parse_lengths(paths[0]).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax[axes["returns1"]],
        data=parse_returns(paths[1]).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=ret_max,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    parse_and_plot(
        args,
        ax[axes["lengths1"]],
        data=parse_lengths(paths[1]).items(),
        data_type=args.type,
        std_scale=std_scale,
        y_div=1,
        title_fontsize=fontsize * fontsize_scale,
        linewidth=linewidth * linewidth_scale,
        ema_beta=ema_beta,
        sma_window=sma_window,
        full_title=False,
    )
    for x in ax.flat:
        if args.split:
            x.grid(True, which="both", axis="both")
        else:
            x.grid(True, which="both", axis="x")
            x.grid(True, which="major", axis="y")
            x.set_xlim(left=0)
        x.minorticks_on()
        x.tick_params(axis="x", labelsize=fontsize * fontsize_scale)
        x.tick_params(axis="y", labelsize=fontsize * fontsize_scale)
        x.xaxis.set_major_formatter(EngFormatter())
    if not args.split:
        for x in [ax[axes["lengths0"]], ax[axes["lengths1"]]]:
            leg = x.legend(
                # handlelength=0.5,
                borderpad=0.05,
                labelspacing=0.2,
                fontsize=fontsize * fontsize_scale * 0.8,
                columnspacing=0.2,
                handletextpad=0.2,
                loc="best",
                ncol=1,
                # bbox_to_anchor=(0.5, 0.0),
                # bbox_transform=fig.transFigure,
            )
            for leg_line in leg.get_lines():
                leg_line.set_linewidth(linewidth * linewidth_scale * 1.25)
    ax[axes["returns0"]].set_ylabel("Return", fontsize=fontsize * fontsize_scale)
    ax[axes["lengths0"]].set_ylabel(
        "Episode Length", fontsize=fontsize * fontsize_scale
    )
    ax[-1, 0].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)
    ax[-1, 1].set_xlabel("Exploration Steps", fontsize=fontsize * fontsize_scale)

    # ax[axes["returns"]].set_ylim([-600, 750])

    filter_str: str = ""
    if ema_beta is not None:
        filter_str = rf"EMA $\beta={ema_beta}$, "
    elif sma_window is not None:
        filter_str = rf"SMA window: {humanize.metric(sma_window)}, "
    fig.suptitle(
        rf"{filter_str}$\mu\pm{std_scale}\sigma$, seeds: {num_seeds}",
        fontsize=fontsize * fontsize_scale,
    )

    # save the figure to file
    figure_file = Path(
        args.path,
        "images",
        f"algo_combined{'_split' if args.split else ''}.{file_format}",
    )
    fig.tight_layout()
    fig.savefig(
        fname=figure_file.as_posix(),
        format=file_format,
        bbox_inches="tight",
        pad_inches=0.0,
    )
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="")
    parser.add_argument("--type", type=str, default="eval")
    parser.add_argument("--show", action="store_true", default=False)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--split", action="store_true", default=False)
    parser.add_argument("--returns", action="store_true", default=False)
    parser.add_argument("--grads", action="store_true", default=False)
    parser.add_argument("--times", action="store_true", default=False)
    parser.add_argument("--actions", action="store_true", default=False)
    parser.add_argument("--lengths", action="store_true", default=False)
    parser.add_argument("--combined4", action="store_true", default=False)
    parser.add_argument("--combined2", action="store_true", default=False)
    parser.add_argument("--combined-envs", action="store_true", default=False)
    parser.add_argument("--all", action="store_true", default=False)
    parser.add_argument("--envs", type=str, nargs="+", default="")
    args = parser.parse_args()

    algo_names = [
        "DTDiffPG",
        "TDIPO",
        "DDiffPG",
        "DIPO",
        "SAC",
        "TD3",
        "DiffQ",
        "ConsistAC",
        "",
    ]
    c = plt.rcParams["axes.prop_cycle"].by_key()["color"]  # theme default
    c1 = sns.color_palette("deep")
    c2 = sns.color_palette("pastel")
    colors = [
        (c1[0], c2[0]),
        (c1[1], c2[1]),
        (c1[2], c2[2]),
        (c1[3], c2[3]),
        (c1[4], c2[4]),
        (c1[5], c2[5]),
        (c1[6], c2[6]),
        (c1[7], c2[7]),
        ("", ""),
    ]
    net_name = {
        "xattn": " (X-ATTN)*",
        "adaln": " (adaLN)*",
        "mlp": " (MLP)",
        "ltt": " (LTT+MLP)",
    }

    env_names = [
        "antmaze-v2",
        "PandaCabinet",
        "Ant-v4",
        "Humanoid-v4",
        "",
    ]
    env_paths = [
        "ais/antmaze2",
        "ais/panda_cabinet",
        "ais_cc/ant",
        "ais_cc/humanoid",
    ]

    ret_max: int = 1
    std_scale: float = 1.0
    ema_beta: Optional[float] = 0.6
    sma_window: Optional[int] = None

    linewidth: float = 2.0
    alpha: float = 0.2
    fontsize: float = 15.0
    file_format: str = "png"

    if args.all:
        for env in args.envs:
            args.env = env
            plot_returns(args)
            plot_grads(args)
            plot_times(args)
            plot_actions(args)
            plot_lengths(args)
            plot_combined4(args)
            plot_combined2(args)
        plot_combined_envs(args)
    else:
        for env in args.envs:
            args.env = env
            if args.returns:
                plot_returns(args)
            if args.grads:
                plot_grads(args)
            if args.times:
                plot_times(args)
            if args.actions:
                plot_actions(args)
            if args.lengths:
                plot_lengths(args)
            if args.combined4:
                plot_combined4(args)
            if args.combined2:
                plot_combined2(args)
        if args.combined_envs:
            plot_combined_envs(args)

    if args.show:
        plt.show()

import json
import os
import matplotlib.pyplot as plt
from loguru import logger
from omegaconf import OmegaConf
from pathlib import Path
from typing import List, Tuple
from copy import deepcopy
import numpy as np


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
        y_std *= std_scale
    else:
        y_mean = y_std = np.array(y)

    return x, (y_mean, y_std)


def parse_results(args):
    Path(args.env_path, "images").mkdir(parents=True, exist_ok=True)

    results = dict()
    for algo_path in os.listdir(args.env_path):
        if algo_path == "images":
            continue
        results[algo_path] = {"eval": [], "train": [], "cfg": []}
        for algo_iter in os.listdir(Path(args.env_path, algo_path)):
            if "bad" in algo_iter or "ignore" in algo_iter:
                continue
            ###
            # fmt: off
            # if "antmaze1" in args.env_path and algo_path in ["td3"] and algo_iter in ["2", "3", "5", "6", "7", "8", "9", "11", "hist_2", "hist_3", "hist_5", "hist_6", "hist_7", "hist_8", "hist_9", "hist_11"]:
            #     continue
            # if "antmaze1" in args.env_path and algo_iter in ["2", "3", "5", "6", "7", "8", "9", "11", "hist_2", "hist_3", "hist_5", "hist_6", "hist_7", "hist_8", "hist_9", "hist_11"]:
            #     continue
            # if "antmaze2" in args.env_path and algo_path in ["td3"] and algo_iter in ["6", "12", "hist_6", "hist_12"]:
            #     continue
            # if "antmaze2" in args.env_path and algo_iter in ["6", "12", "hist_6", "hist_12"]:
            #     continue
            # if "antmaze1" in args.env_path and algo_path in ["sac"] and algo_iter in ["5", "hist_5"]:
            #     continue
            # if "antmaze1" in args.env_path and algo_path in ["dipo"] and algo_iter in ["8", "hist_8"]:
            #     continue
            # if algo_path in ["td3", "sac"]:
            #     continue
            # if algo_iter in ["1", "2", "5", "7", "12", "13", "hist_1", "hist_2", "hist_5", "hist_7", "hist_12", "hist_13"]:
            #     continue
            # fmt: on
            ###
            log_file = Path(args.env_path, algo_path, algo_iter, "stats/stats.jsonl")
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
            results[algo_path]["eval"].append(returns_xy["eval"])
            results[algo_path]["train"].append(returns_xy["train"])
            results[algo_path]["cfg"].append(cfg)

    return results


def plots(args):
    fig = plt.figure(figsize=(22, 10))
    for _algo, data in parse_results(args).items():
        xe, ye, xt, yt = [], [], [], []
        xe_h, ye_h, xt_h, yt_h = [], [], [], []
        ye_mean, ye_std, yt_mean, yt_std = [], [], [], []
        ye_h_mean, ye_h_std, yt_h_mean, yt_h_std = [], [], [], []
        env_name: str = ""
        algo_name: str = ""
        for idx, cfg in enumerate(data["cfg"]):
            env_name = cfg.env.name
            algo_name = cfg.algo.name
            x, y = data["eval"][idx]
            if cfg.use_obs_history:
                xe_h.append(np.array(x))
                ye_h.append(np.array(y))
            else:
                xe.append(np.array(x))
                ye.append(np.array(y))
            x, y = data["train"][idx]
            if cfg.use_obs_history:
                xt_h.append(np.array(x))
                yt_h.append(np.array(y))
            else:
                xt.append(np.array(x))
                yt.append(np.array(y))

        if not args.split:
            step_scale: float = 1
            std_scale: float = 1
            xe, (ye_mean, ye_std) = to_axes(xe, ye, step_scale, std_scale)
            xt, (yt_mean, yt_std) = to_axes(xt, yt, step_scale, std_scale)
            xe_h, (ye_h_mean, ye_h_std) = to_axes(xe_h, ye_h, step_scale, std_scale)
            xt_h, (yt_h_mean, yt_h_std) = to_axes(xt_h, yt_h, step_scale, std_scale)

            print(f"\t{algo_name}")
            print(f"eval  -> x:   {xe.shape},  y:   {ye_mean.shape},  seeds: {len(ye)}")
            print(f"eval  -> x_h: {xe_h.shape},  y_h: {ye_h_mean.shape},  seeds: {len(ye_h)}")
            print(f"train -> x:   {xt.shape}, y:   {yt_mean.shape}, seeds: {len(yt)}")
            print(f"train -> x_h: {xt_h.shape}, y_h: {yt_h_mean.shape}, seeds: {len(yt_h)}")

        # prepare figure subplots for available data
        color = colors[algo_names.index(algo_name)]
        alpha: float = 0.2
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
    plt.ylabel("return")
    plt.legend()
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.subplot(2, 1, 2)
    plt.ylabel("return")
    plt.legend()
    plt.grid(True, which="both", axis="both")
    plt.minorticks_on()
    plt.xlabel("steps")

    # save the figure to file
    figure_file = Path(
        args.env_path, "images", f"algo_stats{'_split' if args.split else ''}.png"
    )
    fig.savefig(figure_file.as_posix(), format="png")
    logger.info(f"saved to: {figure_file}")
    if not args.show:
        plt.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--env-path", type=str, required=True)
    parser.add_argument("--show", action="store_true", default=False)
    parser.add_argument("--split", action="store_true", default=False)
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

    plots(args)
    if args.show:
        plt.show()

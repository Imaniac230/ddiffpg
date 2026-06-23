import json
import matplotlib.pyplot as plt
import seaborn as sns
from loguru import logger
from omegaconf import OmegaConf
from pathlib import Path

sns.set_theme()


def has_values(data, values: str):
    return values in data and len(data[values]) != 0


def has_any_values(data):
    return (
        has_values(data, "train")
        or has_values(data, "eval")
        or has_values(data, "actor")
        or has_values(data, "critic")
        or has_values(data, "dynamic")
    )


def visualize(log_file):
    with open(log_file, "r") as f:
        data = f.readlines()
    data = [json.loads(line) for line in data]
    # print(f"{data}")

    cfg = OmegaConf.load(
        Path(log_file).resolve().parent.parent.joinpath(".hydra/config.yaml")
    )

    # extract (step, val) items from data
    returns_xy = {"eval": [], "train": []}
    losses_xy = {"actor": [], "critic": [], "dynamic": []}
    lengths_xy = {"eval": [], "train": []}
    goals_xy = {"eval": [], "train": []}
    actions_xy = {"train": []}
    for d in data:
        if "eval/return" in d:
            returns_xy["eval"].append((d["global_steps"], d["eval/return"]))
        if "eval/episode_length" in d:
            lengths_xy["eval"].append((d["global_steps"], d["eval/episode_length"]))
        if "eval/successful_goals" in d:
            goals_xy["eval"].append((d["global_steps"], d["eval/successful_goals"]))

        if "train/return" in d:
            returns_xy["train"].append((d["global_steps"], d["train/return"]))
        if "train/actor_loss" in d:
            losses_xy["actor"].append((d["global_steps"], d["train/actor_loss"]))
        if "train/critic_loss" in d:
            losses_xy["critic"].append((d["global_steps"], d["train/critic_loss"]))
        if "train/dynamic_loss" in d:
            losses_xy["dynamic"].append((d["global_steps"], d["train/dynamic_loss"]))
        if "train/episode_length" in d:
            lengths_xy["train"].append((d["global_steps"], d["train/episode_length"]))
        if "train/successful_goals" in d:
            goals_xy["train"].append((d["global_steps"], d["train/successful_goals"]))
        if "train/mean_action" in d:
            actions_xy["train"].append((d["global_steps"], d["train/mean_action"]))

    # unpack the list of tuples to tuple of lists
    for k, v in returns_xy.items():
        returns_xy[k] = list(zip(*v))
    for k, v in losses_xy.items():
        losses_xy[k] = list(zip(*v))
    for k, v in lengths_xy.items():
        lengths_xy[k] = list(zip(*v))
    for k, v in goals_xy.items():
        goals_xy[k] = list(zip(*v))
    for k, v in actions_xy.items():
        actions_xy[k] = list(zip(*v))

    fig = plt.figure(figsize=(22, 10))

    # prepare figure subplots for available data
    rows = 0
    if has_any_values(returns_xy):
        rows += 1
    if has_any_values(losses_xy):
        rows += 1
    if has_any_values(lengths_xy) or has_any_values(actions_xy):
        rows += 1
    if has_any_values(goals_xy):
        rows += 1
    position = 1
    ax = None

    if has_any_values(returns_xy):
        if ax is not None:
            ax.set_xticklabels([])
        # Panel 1: returns: both train and val
        ax = plt.subplot(rows, 1, position)
        if has_values(returns_xy, "train"):
            xs, ys = returns_xy["train"]
            plt.plot(xs, ys, label="train")
            logger.info(f"Max Average Train Return: {max(ys)}")
        if has_values(returns_xy, "eval"):
            xs, ys = returns_xy["eval"]
            plt.plot(xs, ys, label="eval")
            logger.info(f"Max Average Evaluation Return: {max(ys)}")
        plt.ylabel("return")
        plt.legend()
        plt.title(f"{cfg.algo.name}: Average Return From Env Batch")
        plt.grid(True, which="both", axis="both")
        plt.minorticks_on()
        position += 1

    if has_any_values(losses_xy):
        if ax is not None:
            ax.set_xticklabels([])
        # Panel 2: losses: actor, critic, and dynamic
        ax = plt.subplot(rows, 1, position)
        if has_values(losses_xy, "actor"):
            xs, ys = losses_xy["actor"]
            plt.plot(xs, ys, label="actor")
            logger.info(f"Min Average Actor Loss: {min(ys)}")
        if has_values(losses_xy, "critic"):
            xs, ys = losses_xy["critic"]
            plt.plot(xs, ys, label="critic")
            logger.info(f"Min Average Critic Loss: {min(ys)}")
        if has_values(losses_xy, "dynamic"):
            xs, ys = losses_xy["dynamic"]
            plt.plot(xs, ys, label="dynamic")
            logger.info(f"Min Average Dynamic Loss: {min(ys)}")
        plt.ylabel("loss")
        plt.legend()
        plt.title(f"{cfg.algo.name}: Average Loss From Env Batch")
        plt.grid(True, which="both", axis="both")
        plt.minorticks_on()
        position += 1

    if has_any_values(lengths_xy) or has_any_values(actions_xy):
        if ax is not None:
            ax.set_xticklabels([])
        # Panel 3: episode lengths: both train and val (and separate train actions)
        ax = plt.subplot(rows, 1, position)
        if has_values(lengths_xy, "train"):
            xs, ys = lengths_xy["train"]
            plt.plot(xs, ys, label="train")
            logger.info(f"Min Average Train Episode Length: {min(ys)}")
        if has_values(lengths_xy, "eval"):
            xs, ys = lengths_xy["eval"]
            plt.plot(xs, ys, label="eval")
            logger.info(f"Min Average Evaluation Episode Length: {min(ys)}")
        plt.ylabel("episode length")
        plt.legend()
        plt.title(f"{cfg.algo.name}: Average Episode Length and Action From Env Batch")
        plt.grid(True, which="both", axis="both")
        plt.minorticks_on()
        ax.twinx()
        secondary_color = plt.rcParams["axes.prop_cycle"].by_key()["color"][2]
        if has_values(actions_xy, "train"):
            xs, ys = actions_xy["train"]
            plt.plot(xs, ys, color=secondary_color, label="train")
            logger.info(f"Min Average Train Action: {min(ys)}")
        plt.ylabel("action")
        plt.legend()
        plt.minorticks_on()
        position += 1

    if has_any_values(goals_xy):
        if ax is not None:
            ax.set_xticklabels([])
        # Panel 4: successfully completed goals: both train and val
        ax = plt.subplot(rows, 1, position)
        if has_values(goals_xy, "train"):
            xs, ys = goals_xy["train"]
            plt.plot(xs, ys, label="train")
            logger.info(f"Total Average Train Successful Goals: {max(ys)}")
        if has_values(goals_xy, "eval"):
            xs, ys = goals_xy["eval"]
            plt.plot(xs, ys, label="eval")
            logger.info(f"Total Average Evaluation Successful Goals: {max(ys)}")
        plt.ylabel("successful goals")
        plt.legend()
        plt.title(f"{cfg.algo.name}: Average Successful Goals From Env Batch")
        plt.grid(True, which="both", axis="both")
        plt.minorticks_on()
        position += 1

    plt.xlabel("steps")

    # save the figure to file
    log_path = Path(log_file).resolve()
    figure_file = log_path.parent.parent.joinpath(
        "images", log_path.parts[-1].replace(".jsonl", ".png")
    ).as_posix()
    fig.savefig(figure_file, format="png")
    logger.info(f"saved to: {figure_file}")
    plt.close()

import ast
import platform
import random
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from copy import deepcopy
from typing import Tuple, List
import gym
import numpy as np
import torch
import wandb
from loguru import logger
from omegaconf import OmegaConf
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme()


def init_wandb(cfg):
    wandb_cfg = OmegaConf.to_container(cfg, resolve=True,
                                       throw_on_missing=True)
    wandb_cfg['hostname'] = platform.node()
    wandb_kwargs = cfg.logging.wandb
    wandb_tags = wandb_kwargs.get('tags', None)
    if wandb_tags is not None and isinstance(wandb_tags, str):
        wandb_kwargs['tags'] = [wandb_tags]
    if cfg.artifact is not None:
        wandb_id = cfg.artifact.split("/")[-1].split(":")[0]
        wandb_run = wandb.init(**wandb_kwargs, config=wandb_cfg, id=wandb_id, resume="must")
    else:
        wandb_run = wandb.init(**wandb_kwargs, config=wandb_cfg)
    logger.warning(f'Wandb run dir:{wandb_run.dir}')
    logger.warning(f'Project name:{wandb_run.project_name()}')
    return wandb_run


def preprocess_cfg(cfg, if_ddiffpg=True, if_transformer=False):
    # process cfg for different environments
    if cfg.env.name == 'antmaze-v1':
        cfg.env.resolution = 255
        cfg.env.random_init = True
        cfg.max_step = 3000000
        if if_ddiffpg:
            cfg.algo.cluster_threshold = 50
    elif cfg.env.name == 'antmaze-v2':
        cfg.env.resolution = 357
        cfg.max_step = 6000000 if if_transformer else 3000000
        if if_ddiffpg:
            cfg.algo.cluster_threshold = 70
    elif cfg.env.name == 'antmaze-v3':
        cfg.env.resolution = 459
        cfg.max_step = 4000000
        if if_ddiffpg:
            cfg.algo.cluster_threshold = 70
    elif cfg.env.name == 'antmaze-v4':
        cfg.env.resolution = 357
        cfg.max_step = 5000000
        if if_ddiffpg:
            cfg.algo.cluster_threshold = 50
    else:
        if if_ddiffpg:
            cfg.algo.use_downsampling = True
        cfg.max_step = 6000000 if if_transformer else 3000000
    return cfg

def load_class_from_path(cls_name, path):
    mod_name = 'MOD%s' % cls_name
    import importlib.util
    import sys
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[cls_name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, cls_name)


def set_random_seed(seed=None):
    if seed is None:
        max_seed_value = np.iinfo(np.uint32).max
        min_seed_value = np.iinfo(np.uint32).min
        seed = random.randint(min_seed_value, max_seed_value)
    np.random.seed(seed)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info(f'Setting random seed to:{seed}')
    return seed


def set_print_formatting():
    """ formats numpy print """
    configs = dict(
        precision=6,
        edgeitems=30,
        linewidth=1000,
        threshold=5000,
    )
    np.set_printoptions(suppress=True,
                        formatter=None,
                        **configs)
    torch.set_printoptions(sci_mode=False, **configs)


def pathlib_file(file_name):
    if isinstance(file_name, str):
        file_name = Path(file_name)
    elif not isinstance(file_name, Path):
        raise TypeError(f'Please check the type of the filename:{file_name}')
    return file_name


def list_class_names(dir_path):
    """
    Return the mapping of class names in all files
    in dir_path to their file path.
    Args:
        dir_path (str): absolute path of the folder.
    Returns:
        dict: mapping from the class names in all python files in the
        folder to their file path.
    """
    dir_path = pathlib_file(dir_path)
    py_files = list(dir_path.rglob('*.py'))
    py_files = [f for f in py_files if f.is_file() and f.name != '__init__.py']
    cls_name_to_path = dict()
    for py_file in py_files:
        with py_file.open() as f:
            node = ast.parse(f.read())
        classes_in_file = [n for n in node.body if isinstance(n, ast.ClassDef)]
        cls_names_in_file = [c.name for c in classes_in_file]
        for cls_name in cls_names_in_file:
            cls_name_to_path[cls_name] = py_file
    return cls_name_to_path


class Tracker:
    def __init__(self, max_len):
        self.moving_average = deque([0 for _ in range(max_len)], maxlen=max_len)
        self.max_len = max_len

    def __repr__(self):
        return self.moving_average.__repr__()

    def update(self, value):
        if isinstance(value, np.ndarray) or isinstance(value, torch.Tensor):
            self.moving_average.extend(value.tolist())
        elif isinstance(value, Sequence):
            self.moving_average.extend(value)
        else:
            self.moving_average.append(value)

    def mean(self):
        return np.mean(self.moving_average)

    def std(self):
        return np.std(self.moving_average)

    def max(self):
        return np.max(self.moving_average)


def get_action_dim(action_space):
    if isinstance(action_space, gym.spaces.Discrete):
        act_size = action_space.n
    elif isinstance(action_space, gym.spaces.Box):
        act_size = action_space.shape[0]
    else:
        raise TypeError
    return act_size


def normalize(input, normalize_tuple):
    if normalize_tuple is not None:
        current_mean, current_var, epsilon = normalize_tuple
        y = (input - current_mean.float()) / torch.sqrt(current_var.float() + epsilon)
        y = torch.clamp(y, min=-5.0, max=5.0)
        return y
    return input


def capture_keyboard_interrupt():
    import signal
    import sys
    def signal_handler(signal, frame):
        print('You pressed Ctrl+C!')
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)


def handle_timeout(dones, info):
    timeout_key = 'time_outs'  # 'TimeLimit.truncated'
    timeout_envs = None
    if timeout_key in info:
        timeout_envs = info[timeout_key]
    if timeout_envs is not None:
        dones = torch.logical_xor(dones, timeout_envs).type(torch.float32)

    return dones


def aggregate_traj_info(infos, key, single_info=False):
    if single_info:
        infos = [infos]
    if isinstance(infos[0], Sequence):
        out = []
        for info in infos:
            time_out = []
            for env_info in info:
                time_out.append(env_info[key])
            out.append(np.stack(time_out))
        out = stack_data(out)
    elif isinstance(infos[0], dict):
        out = []
        for info in infos:
            tensor = info[key]
            out.append(tensor)
        out = stack_data(out)
    else:
        raise NotImplementedError
    if single_info:
        out = out.squeeze(0)
    return out


def stack_data(data, torch_to_numpy=False, dim=0):
    if isinstance(data[0], dict):
        out = dict()
        for key in data[0].keys():
            out[key] = stack_data([x[key] for x in data], dim=dim)
        return out
    try:
        ret = torch.stack(data, dim=dim)
        if torch_to_numpy:
            ret = ret.cpu().numpy()
    except:
        # if data is a list of arrays that do not have same shapes (such as point cloud)
        ret = data
    return ret


class DensityTracker:
    def __init__(self, env_kwargs, resolution, type='coverage'):
        self.env_kwargs = env_kwargs
        self.maze_map = env_kwargs['maze_map']
        self.maze_size = env_kwargs['maze_size_scaling']
        self.res = resolution
        self.type = type
        self.mat, self.reset = self.generate_mat(env_kwargs['maze_map'])
        self.num_entries = (self.mat == 0).sum()

    def generate_mat(self, maze_map):
        scaled_mat = torch.zeros((self.res, self.res))
        assert self.res % len(maze_map) == 0
        scale = self.res // len(maze_map)
        for i in range(len(maze_map)):
            for j in range(len(maze_map[i])):
                for n in range(scale):
                    for m in range(scale):
                        if maze_map[i][j] == 1:
                            scaled_mat[i*scale+m][j*scale+n] = -1
                        elif maze_map[i][j] == 'g':
                            pass
                        elif maze_map[i][j] == 0:
                            pass
                        elif maze_map[i][j] == 'r':
                            reset = (i, j)
                        else:
                            assert 0
        reset = [reset[0]*scale+scale//2, reset[1]*scale+scale//2]
        return scaled_mat, reset

    def convert_pos_to_idx(self, pos):
        # assume maze is a square
        idx = pos / self.maze_size * (self.res // len(self.maze_map))
        idx_x = (-idx[:, 1] + self.reset[0]).type(torch.int64)
        idx_y = (idx[:, 0] + self.reset[1]).type(torch.int64)
        return idx_x, idx_y

    def update_mat(self, pos, value=None):
        idx_x, idx_y = self.convert_pos_to_idx(pos)
        if value is not None:
            assert value.shape[0] == pos.shape[0]
            self.mat[idx_x, idx_y] = value
        else:
            self.mat[idx_x, idx_y] += 1

    def plot_heatmap(self):
        fig, ax = plt.subplots()
        mat = deepcopy(self.mat).numpy()
        mat[mat==-1] = 0
        with sns.axes_style("white"):
            if self.type == 'qvalue':
                ax = sns.heatmap(mat, vmax=10, square=True, cmap='Reds', linewidths=0, rasterized=True)
            else:
                ax = sns.heatmap(mat, vmax=100, square=True, cmap='Reds', linewidths=0, rasterized=True)
            ax.set(xticklabels=[])
            ax.set(yticklabels=[])
            fig.canvas.draw()  # Draw the canvas, cache the renderer
            # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
            image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
            # reversed converts (W, H) from get_width_height to (H, W)
            image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
            plt.close()
        return image

    def get_density(self):
        return (self.mat > 0).sum() / self.num_entries


class ObservationTracker:
    def __init__(
        self, observation_space, history_length: int = 1, eval_mode: bool = False
    ) -> None:
        assert history_length > 0, "History must have at least one observation."
        self.history_length = history_length
        self.observation_space = observation_space
        self.eval_mode = eval_mode

        self._num_envs: int = (
            self.observation_space.shape[0]
            if len(self.observation_space.shape) > 1
            else 1
        )
        self._observation_history = [
            deque([], maxlen=self.history_length) for _ in range(self._num_envs)
        ]

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (
            self._num_envs,
            self.history_length,
            self.observation_space.shape[
                1 if len(self.observation_space.shape) > 1 else 0
            ],
        )

    def reset(self, obs, indices: List[int] = []) -> np.ndarray:
        inverse_indices = []
        if len(indices) != 0:
            assert len(indices) <= self._num_envs, (
                "Number of indices exceeds the number of environments."
            )
            inverse_indices = [i for i in range(self._num_envs) if i not in indices]

        for i, o in enumerate(self._observation_history):
            if (len(indices) == 0) or i in indices:
                o.clear()
                self._observation_history[i] = o

        if self.eval_mode:
            self._update(obs)
            # NOTE: If resetting asynchronously with indices, make sure to
            # always fill in the reset envs up to the current history.
            if len(inverse_indices) != 0:
                current_history_len = len(self._observation_history[inverse_indices[0]])
                for _ in range(current_history_len - 1):
                    self._update(obs, indices)
            return self.get()

        if len(inverse_indices) != 0:
            self._update(obs, inverse_indices)
        for _ in range(self.history_length):
            self._update(obs, indices)
        return self.get()

    def update(self, obs) -> np.ndarray:
        self._update(obs)
        return self.get()

    def get(self) -> np.ndarray:
        return np.array(self._observation_history)  # shape (num_envs, length, obs_size)

    def _update(self, obs, indices: List[int] = []):
        assert self.observation_space.shape == obs.shape, (
            "Observation shape does not match configured space."
        )
        assert (len(indices) == 0) or (len(indices) <= self._num_envs), (
            "Number of indices exceeds the number of environments."
        )

        if self._num_envs == 1:
            # NOTE: Make sure obs have the right shape in case they come from a single vectorized env.
            self._observation_history[0].append(obs.squeeze())
            return

        for i in range(self._num_envs):
            if (len(indices) == 0) or i in indices:
                self._observation_history[i].append(obs[i, :])


class GoalTracker:
    def __init__(self, limits, resolution):
        assert len(limits) == len(resolution)
        self.lim_xy = np.array(limits)
        self.res_xy = np.array(resolution)
        assert (self.res_xy % 2 != 0).all(), "Resolution does not account for the zero axis."
        self.scale_xy = 2 * self.lim_xy / (self.res_xy - 1)
        self.center_xy = self.res_xy // 2
        self.exp_mat = torch.zeros((self.res_xy[1], self.res_xy[0]))
        self.cov_mat = torch.zeros((self.res_xy[1], self.res_xy[0]))
        self.num_entries = (self.exp_mat == 0).sum()
    
    @property
    def exploration_mat(self):
        return self.exp_mat
    
    @property
    def coverage_mat(self):
        return self.cov_mat
    
    def idx_to_goal_xy(self, idx_x: int, idx_y: int):
        x, y = idx_y, idx_x
        x = self.exp_mat.shape[1] - 1 - x
        return self.scale_xy * (self.center_xy - np.array([x, y]))
    
    def idx_to_goal_x(self, idx_x: int):
        gx, _ = self.idx_to_goal_xy(idx_x, idx_x)
        return gx
    
    def idx_to_goal_y(self, idx_y: int):
        _, gy = self.idx_to_goal_xy(idx_y, idx_y)
        return gy

    def goals_to_idx(self, goals: np.ndarray):
        goals = goals.clip(-self.lim_xy, self.lim_xy)
        xy = (self.center_xy - (goals / self.scale_xy)).round().astype(np.int64)
        if len(goals.shape) > 1:
            xy[:, 0] = self.exp_mat.shape[1] - 1 - xy[:, 0]
            return xy[:, 1], xy[:, 0]
        xy[0] = self.exp_mat.shape[1] - 1 - xy[0]
        return xy[1], xy[0]

    def update_exploration_mat(self, goals: np.ndarray, value=None):
        self._update_mat(self.exp_mat, goals, value)
    
    def update_coverage_mat(self, goals: np.ndarray, value=None):
        self._update_mat(self.cov_mat, goals, value)
        
    def _update_mat(self, mat: torch.Tensor, goals: np.ndarray, value=None):
        idx = self.goals_to_idx(goals)
        if value is not None:
            assert value.shape[0] == goals.shape[0]
            mat[idx] = value
        else:
            mat[idx] += 1

    def plot_heatmap(self, in_mat: torch.Tensor, vmax: float = 100):
        fig, ax = plt.subplots()
        mat = deepcopy(in_mat)
        with sns.axes_style("white"):
            ax = sns.heatmap(mat, vmax=vmax, square=True, cmap="Reds", linewidths=0, rasterized=True)
            xticks = np.arange(mat.shape[1], step=20)
            yticks = np.arange(mat.shape[0], step=20)
            ax.set_xticks(ticks=xticks, labels=[round(self.idx_to_goal_x(idx), ndigits=1) for idx in xticks])
            ax.set_yticks(ticks=yticks, labels=[round(self.idx_to_goal_y(idx), ndigits=1) for idx in yticks])
            ax.set_xlabel(r"$v_{X}$ [$\frac{\mathrm{m}}{\mathrm{s}}$]")
            ax.set_ylabel(r"$\omega_{Z}$ [$\frac{\mathrm{rad}}{\mathrm{s}}$]")
            fig.tight_layout()
            fig.canvas.draw()  # Draw the canvas, cache the renderer
            # image_flat = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')  # (H * W * 3,)
            image_flat = np.asarray(fig.canvas.renderer.buffer_rgba())[:,:,:3]  # (H * W * 3,)
            # reversed converts (W, H) from get_width_height to (H, W)
            image = image_flat.reshape(*reversed(fig.canvas.get_width_height()), 3)
            plt.close()
        return image

    def get_exploration_density(self):
        return (self.exp_mat > 0).sum() / self.num_entries
    
    def get_coverage_density(self):
        return (self.cov_mat > 0).sum() / self.num_entries

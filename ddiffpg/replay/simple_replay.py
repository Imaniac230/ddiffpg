import torch
from copy import deepcopy
from typing import Tuple


def get_horizon_batch_indices(horizon_id_buffer, batch_size, horizon_len, device=None):
    assert horizon_len > 0
    if device is None:
        device = horizon_id_buffer.device
    _, horizon_counts = torch.unique_consecutive(horizon_id_buffer, return_counts=True)
    assert torch.all(horizon_counts <= horizon_len)
    assert (batch_size // horizon_len) != 0
    horizon_idx = torch.cat([torch.zeros(1, dtype=torch.long, device=device), torch.where(horizon_id_buffer[1:] != horizon_id_buffer[:-1])[0] + 1])
    assert horizon_idx.shape == horizon_counts.shape

    indices = torch.randint(horizon_idx.shape[0], size=(batch_size // horizon_len,), device=device)
    start = horizon_idx[indices]
    end = start + horizon_counts[indices]
    indices = [torch.arange(s, e, device=device) for s, e in zip(start, end)]

    # make sure we dont merge two consecutive horizons with the same ids
    new_horizon_id = []
    for horizon in indices:
        chunk = horizon_id_buffer[horizon]
        if new_horizon_id and (new_horizon_id[-1][-1] == chunk[0]):
            chunk += 1
        new_horizon_id.append(chunk)
    new_horizon_id = torch.cat(new_horizon_id)
    indices = torch.cat(indices)
    _, horizon_counts = torch.unique_consecutive(new_horizon_id, return_counts=True)
    assert torch.all(horizon_counts <= horizon_len)
    assert new_horizon_id.shape == horizon_id_buffer[indices].shape
    assert horizon_counts.sum() == indices.shape[0]

    return indices, new_horizon_id

def create_buffer(capacity, obs_dim, action_dim, obs_hist_dim=(0,0), goal_obs_dim=0, device='cuda'):
    if isinstance(capacity, int):
        capacity = (capacity,)
    buf_obs_size = (*capacity, obs_dim) if isinstance(obs_dim, int) else (*capacity, *obs_dim)
    buf_obs = torch.empty(buf_obs_size,
                          dtype=torch.float32, device=device)
    buf_action = torch.empty((*capacity, int(action_dim)),
                             dtype=torch.float32, device=device)
    buf_reward = torch.empty((*capacity, 1),
                             dtype=torch.float32, device=device)
    buf_next_obs = torch.empty(buf_obs_size,
                               dtype=torch.float32, device=device)
    buf_done = torch.empty((*capacity, 1),
                           dtype=torch.bool, device=device)
    buf_obs_hist = None if obs_hist_dim[0] == 0 else torch.empty((*capacity, *obs_hist_dim),
                                                                 dtype=torch.float32, device=device)
    buf_goal_obs = None if goal_obs_dim == 0 else torch.empty((*capacity, goal_obs_dim),
                                                                  dtype=torch.float32, device=device)
    buf_next_goal_obs = None if goal_obs_dim == 0 else torch.empty((*capacity, goal_obs_dim),
                                                                  dtype=torch.float32, device=device)
    return buf_obs, buf_action, buf_next_obs, buf_reward, buf_done, buf_obs_hist, buf_goal_obs, buf_next_goal_obs


class ReplayBuffer:
    def __init__(self, capacity: int,
                 obs_dim: int,
                 action_dim: int,
                 obs_hist_dim: Tuple[int, int] = (0,0),
                 goal_obs_dim: int = 0,
                 horizon_len: int = 1,
                 device='cpu',
                 ):
        self.obs_dim = obs_dim
        if isinstance(obs_dim, int):
            self.obs_dim = (self.obs_dim,)
        self.action_dim = action_dim
        self.obs_hist_dim = obs_hist_dim
        self.goal_obs_dim = goal_obs_dim
        self.device = device
        self.next_p = 0  # next pointer
        self.if_full = False
        self.cur_capacity = 0  # current capacity
        self.capacity = int(capacity)
        self.total_samples = 0
        self.horizon_len = horizon_len
        self.sample_idx = None

        ret = create_buffer(capacity=self.capacity, obs_dim=obs_dim, action_dim=action_dim, obs_hist_dim=obs_hist_dim, goal_obs_dim=goal_obs_dim, device=device)
        self.buf_obs, self.buf_action, self.buf_next_obs, self.buf_reward, self.buf_done,\
            self.buf_obs_hist, self.buf_goal_obs, self.buf_next_goal_obs = ret
        self.buf_target_action = torch.empty_like(self.buf_action)
        self.buf_horizon_id = torch.zeros_like(self.buf_done).long()

    @torch.no_grad()
    def add_to_buffer(self, trajectory):
        obs, actions, rewards, next_obs, dones, obs_hist, goal_obs, next_goal_obs, horizon_ids = trajectory
        obs = obs.reshape(-1, *self.obs_dim)
        actions = actions.reshape(-1, self.action_dim)
        rewards = rewards.reshape(-1, 1)
        next_obs = next_obs.reshape(-1, *self.obs_dim)
        dones = dones.reshape(-1, 1).bool()
        if (self.obs_hist_dim[0] != 0) and obs_hist is not None:
            obs_hist = obs_hist.reshape(-1, *self.obs_hist_dim)
        if (self.goal_obs_dim != 0) and goal_obs is not None:
            goal_obs = goal_obs.reshape(-1, self.goal_obs_dim)
        if (self.goal_obs_dim != 0) and next_goal_obs is not None:
            next_goal_obs = next_goal_obs.reshape(-1, self.goal_obs_dim)
        if horizon_ids is not None:
            horizon_ids = horizon_ids.reshape(-1, 1).long()
        p = self.next_p + rewards.shape[0]
        self.total_samples += rewards.shape[0]

        if p > self.capacity:
            self.if_full = True
            p = p - self.capacity

            if horizon_ids is not None:
                while (self.buf_horizon_id[self.next_p - 1] == horizon_ids[0]) or (
                    self.buf_horizon_id[p] == horizon_ids[-1]
                ):
                    horizon_ids += 1

            self.buf_obs[self.next_p:self.capacity] = obs[:self.capacity - self.next_p]
            self.buf_action[self.next_p:self.capacity] = actions[:self.capacity - self.next_p]
            self.buf_target_action[self.next_p:self.capacity] = actions[:self.capacity - self.next_p]
            self.buf_reward[self.next_p:self.capacity] = rewards[:self.capacity - self.next_p]
            self.buf_next_obs[self.next_p:self.capacity] = next_obs[:self.capacity - self.next_p]
            self.buf_done[self.next_p:self.capacity] = dones[:self.capacity - self.next_p]
            if self.buf_obs_hist is not None and obs_hist is not None:
                self.buf_obs_hist[self.next_p:self.capacity] = obs_hist[:self.capacity - self.next_p]
            if self.buf_goal_obs is not None and goal_obs is not None:
                self.buf_goal_obs[self.next_p:self.capacity] = goal_obs[:self.capacity - self.next_p]
            if self.buf_next_goal_obs is not None and next_goal_obs is not None:
                self.buf_next_goal_obs[self.next_p:self.capacity] = next_goal_obs[:self.capacity - self.next_p]
            if horizon_ids is not None:
                self.buf_horizon_id[self.next_p:self.capacity] = horizon_ids[:self.capacity - self.next_p]

            self.buf_obs[0:p] = obs[-p:]
            self.buf_action[0:p] = actions[-p:]
            self.buf_target_action[0:p] = actions[-p:]
            self.buf_reward[0:p] = rewards[-p:]
            self.buf_next_obs[0:p] = next_obs[-p:]
            self.buf_done[0:p] = dones[-p:]
            if self.buf_obs_hist is not None and obs_hist is not None:
                self.buf_obs_hist[0:p] = obs_hist[-p:]
            if self.buf_goal_obs is not None and goal_obs is not None:
                self.buf_goal_obs[0:p] = goal_obs[-p:]
            if self.buf_next_goal_obs is not None and next_goal_obs is not None:
                self.buf_next_goal_obs[0:p] = next_goal_obs[-p:]
            if horizon_ids is not None:
                self.buf_horizon_id[0:p] = horizon_ids[-p:]
        else:
            self.buf_obs[self.next_p:p] = obs
            self.buf_action[self.next_p:p] = actions
            self.buf_target_action[self.next_p:p] = actions
            self.buf_reward[self.next_p:p] = rewards
            self.buf_next_obs[self.next_p:p] = next_obs
            self.buf_done[self.next_p:p] = dones
            if self.buf_obs_hist is not None and obs_hist is not None:
                self.buf_obs_hist[self.next_p:p] = obs_hist
            if self.buf_goal_obs is not None and goal_obs is not None:
                self.buf_goal_obs[self.next_p:p] = goal_obs
            if self.buf_next_goal_obs is not None and next_goal_obs is not None:
                self.buf_next_goal_obs[self.next_p:p] = next_goal_obs
            if horizon_ids is not None:
                if self.buf_horizon_id[self.next_p - 1] == horizon_ids[0]:
                    horizon_ids += 1
                self.buf_horizon_id[self.next_p:p] = horizon_ids

        self.next_p = p  # update pointer
        self.cur_capacity = self.capacity if self.if_full else self.next_p

    @torch.no_grad()
    def sample_batch(self, batch_size, horizon=False):
        horizon_id = None
        if horizon:
            indices, horizon_id = get_horizon_batch_indices(self.buf_horizon_id[:self.cur_capacity], batch_size, self.horizon_len)        
        else:
            indices = torch.randint(self.cur_capacity, size=(batch_size,), device=self.device)
        self.sample_idx = indices

        return (
            self.buf_obs[indices].to(self.device),
            self.buf_action[indices].to(self.device),
            self.buf_target_action[indices].to(self.device),
            self.buf_reward[indices].to(self.device),
            self.buf_next_obs[indices].to(self.device),
            self.buf_done[indices].to(self.device).float(),
            # NOTE: Optional new trajectory elements.
            self.buf_obs_hist[indices].to(self.device) if self.buf_obs_hist is not None else None,
            self.buf_goal_obs[indices].to(self.device) if self.buf_goal_obs is not None else None,
            self.buf_next_goal_obs[indices].to(self.device) if self.buf_next_goal_obs is not None else None,
            horizon_id,
        )

    @torch.no_grad()
    def update_target_action(self, new_action):
        self.buf_target_action[self.sample_idx] = new_action

class DiffusionReplayBuffer:
    def __init__(self, capacity: int,
                 obs_dim: int,
                 action_dim: int,
                 obs_hist_dim: Tuple[int, int] = (0,0),
                 goal_obs_dim: int = 0,
                 horizon_len: int = 1,
                 device='cpu',
                 ):
        self.obs_dim = obs_dim
        if isinstance(obs_dim, int):
            self.obs_dim = (self.obs_dim,)
        self.action_dim = action_dim
        self.obs_hist_dim = obs_hist_dim
        self.goal_obs_dim = goal_obs_dim
        self.device = device
        self.cur_capacity = 0  # current capacity
        self.capacity = int(capacity)
        self.horizon_len = horizon_len
        self.last_sample = None

        self.buf_obs = None
        self.buf_action = None 
        self.buf_next_obs = None
        self.buf_reward = None 
        self.buf_done = None
        self.buf_id = None
        self.buf_target_action = None
        self.buf_obs_hist = None
        self.buf_goal_obs = None
        self.buf_next_goal_obs = None
        self.buf_horizon_id = None

    @torch.no_grad()
    def add_to_buffer(self, trajectory, traj_id, traj_horizon_id):
        obs, actions, target_actions, rewards, next_obs, dones, obs_hist, goal_obs, next_goal_obs = trajectory
        # reformat data
        obs = obs.reshape(-1, *self.obs_dim)
        actions = actions.reshape(-1, self.action_dim)
        target_actions = target_actions.reshape(1, -1, self.action_dim)
        rewards = rewards.reshape(-1, 1)
        next_obs = next_obs.reshape(-1, *self.obs_dim)
        dones = dones.reshape(-1, 1).bool()
        traj_id = torch.ones_like(rewards) * traj_id
        if (self.obs_hist_dim[0] != 0) and obs_hist is not None:
            obs_hist = obs_hist.reshape(-1, *self.obs_hist_dim)
        if (self.goal_obs_dim != 0) and goal_obs is not None:
            goal_obs = goal_obs.reshape(-1, self.goal_obs_dim)
        if (self.goal_obs_dim != 0) and next_goal_obs is not None:
            next_goal_obs = next_goal_obs.reshape(-1, self.goal_obs_dim)
        traj_horizon_id = traj_horizon_id.reshape(-1, 1).long()
        
        if self.buf_obs is None:
            self.buf_obs = obs
            self.buf_action = actions
            self.buf_next_obs = next_obs
            self.buf_reward = rewards
            self.buf_done = dones
            self.buf_id = traj_id
            self.buf_target_action = target_actions
            if obs_hist is not None:
                self.buf_obs_hist = obs_hist
            if goal_obs is not None:
                self.buf_goal_obs = goal_obs
            if next_goal_obs is not None:
                self.buf_next_goal_obs = next_goal_obs
            self.buf_horizon_id = traj_horizon_id
        else:
            target_actions = target_actions.repeat(self.buf_target_action.shape[0], 1, 1)
            self.buf_obs = torch.cat([self.buf_obs, obs])
            self.buf_action = torch.cat([self.buf_action, actions])
            self.buf_next_obs = torch.cat([self.buf_next_obs, next_obs])
            self.buf_reward = torch.cat([self.buf_reward, rewards])
            self.buf_done = torch.cat([self.buf_done, dones])
            self.buf_id = torch.cat([self.buf_id, traj_id])
            self.buf_target_action = torch.cat([self.buf_target_action, target_actions], dim=1)
            if self.buf_obs_hist is not None and obs_hist is not None:
                self.buf_obs_hist = torch.cat([self.buf_obs_hist, obs_hist])
            if self.buf_goal_obs is not None and goal_obs is not None:
                self.buf_goal_obs = torch.cat([self.buf_goal_obs, goal_obs])
            if self.buf_next_goal_obs is not None and next_goal_obs is not None:
                self.buf_next_goal_obs = torch.cat([self.buf_next_goal_obs, next_goal_obs])
            if self.buf_horizon_id[-1] == traj_horizon_id[0]:
                traj_horizon_id += 1
            self.buf_horizon_id = torch.cat([self.buf_horizon_id, traj_horizon_id])

        self.cur_capacity = self.buf_obs.shape[0]

    @torch.no_grad()
    def sample_batch(self, batch_size, cluster_idx, target_idx, horizon=False):
        available_idx = torch.where(torch.isin(self.buf_id, torch.tensor(cluster_idx, device=self.device)))[0]

        horizon_id = None
        if horizon:
            select_idx = torch.zeros(self.buf_horizon_id.shape[0], dtype=bool)
            select_idx[available_idx] = True
            indices, horizon_id = get_horizon_batch_indices(self.buf_horizon_id_at(select_idx), batch_size, self.horizon_len)
        else:
            indices = torch.randint(available_idx.shape[0], size=(batch_size,), device=self.device)
        indices = available_idx[indices]

        return (
            self.buf_obs[indices].to(self.device),
            self.buf_action[indices].to(self.device),
            self.buf_target_action[target_idx, indices].to(self.device),
            self.buf_reward[indices].to(self.device),
            self.buf_next_obs[indices].to(self.device),
            self.buf_done[indices].to(self.device).float(),
            # NOTE: Optional new trajectory elements.
            self.buf_obs_hist[indices].to(self.device) if self.buf_obs_hist is not None else None,
            self.buf_goal_obs[indices].to(self.device) if self.buf_goal_obs is not None else None,
            self.buf_next_goal_obs[indices].to(self.device) if self.buf_next_goal_obs is not None else None,
            horizon_id,
        ), indices
    
    def remove(self, target_idx):
        remove_idx = torch.where(torch.isin(self.buf_id, torch.tensor(target_idx, device=self.device)))[0]
        keep_idx = torch.ones(self.buf_obs.shape[0], dtype=bool)
        keep_idx[remove_idx] = False
        prev = len(set(torch.unique(self.buf_id).tolist()))

        self.buf_obs = self.buf_obs[keep_idx]
        self.buf_action = self.buf_action[keep_idx]
        self.buf_next_obs = self.buf_next_obs[keep_idx]
        self.buf_reward = self.buf_reward[keep_idx]
        self.buf_done = self.buf_done[keep_idx]
        self.buf_id = self.buf_id[keep_idx]
        self.buf_target_action = self.buf_target_action[:, keep_idx]
        if self.buf_obs_hist is not None:
            self.buf_obs_hist = self.buf_obs_hist[keep_idx]
        if self.buf_goal_obs is not None:
            self.buf_goal_obs = self.buf_goal_obs[keep_idx]
        if self.buf_next_goal_obs is not None:
            self.buf_next_goal_obs = self.buf_next_goal_obs[keep_idx]
        self.buf_horizon_id = self.buf_horizon_id_at(keep_idx)
        after = len(set(torch.unique(self.buf_id).tolist()))

        assert prev == after + len(target_idx)

    def get_buffer_size(self, cluster_idx):
        if self.buf_id is None:
            return 0
        return torch.where(torch.isin(self.buf_id, torch.tensor(cluster_idx).to(self.device)))[0].shape[0]
    
    def update_target_action_dim(self, indices):
        if len(indices) == 0:
            return
        new_target_action = [deepcopy(self.buf_target_action[0])]
        assert max(indices) < self.buf_target_action.shape[0]
        for idx in indices:
            if idx == -1:
                new_target_action.append(deepcopy(self.buf_action))
            else:
                new_target_action.append(deepcopy(self.buf_target_action[idx]))
        self.buf_target_action = torch.stack(new_target_action)

    @torch.no_grad()
    def update_target_action(self, new_action, indices, i):
        self.buf_target_action[i, indices] = new_action
    
    @torch.no_grad()
    def buf_horizon_id_at(self, indices):
        if self.buf_horizon_id is None:
            return torch.tensor([])
        assert indices.shape[0] == self.buf_horizon_id.shape[0]

        selected, counts = torch.unique_consecutive(indices, return_counts=True)
        selected_counts = counts[selected]
        selected_indices = torch.where(indices)[0]
        assert len(selected_indices) == selected_counts.sum()

        out_horizon_id = torch.tensor([], dtype=self.buf_horizon_id.dtype, device=self.buf_horizon_id.device)
        offset = 0
        for i in range(len(selected_counts)):
            idx_group = selected_indices[offset:offset + selected_counts[i]]
            offset += selected_counts[i]

            new_group = self.buf_horizon_id[idx_group]
            if (len(out_horizon_id) > 0) and (out_horizon_id[-1] == new_group[0]):
                new_group += 1
            out_horizon_id = torch.cat([out_horizon_id, new_group])
        return out_horizon_id

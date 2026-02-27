import torch
import numpy as np
import random
from copy import deepcopy
from ddiffpg.replay.simple_replay import create_buffer, DiffusionReplayBuffer, get_horizon_batch_indices
from ddiffpg.utils.Q_scheduler import Q_scheduler
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from dtaidistance import dtw_ndim
from collections import deque
from typing import Tuple


#FIXME(velocity-space-clustering): we'll want to perform clustering based on some combination of
# wheel observations, lin/ang velocity/acceleration observations, and environment params, since multiple
# velocity (and possibly other variables as well) observations can still correspond to a single mode


class DiffusionGoalBuffer:
    def __init__(self, cfg,
                 capacity: int,
                 obs_dim: int,
                 action_dim: int,
                 num_envs: int,
                 max_episode_len: int = 1000,
                 obs_hist_dim: Tuple[int, int] = (0,0),
                 goal_obs_dim: int = 0,
                 horizon_len: int = 0,
                 device='cpu',
                 ):
        self.cfg = cfg
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.obs_hist_dim = obs_hist_dim
        self.goal_obs_dim = goal_obs_dim
        self.device = device
        self.env_num = num_envs
        self.max_episode_len = max_episode_len
        self.capacity = capacity
        self.horizon_len = horizon_len
        
        if 'Orpheus' in self.cfg.env.name:
            # NOTE: Four wheel velocities from observations.
            self.traj_obs_slice = (5,9)
        elif 'antmaze' in self.cfg.env.name:
            self.traj_obs_slice = (0,2)
        else:
            self.traj_obs_slice = (0,3)
        
        self.unsuccess = []
        self.unsuccess_id = []
        self.success_id = []
        self.success = []
        self.lengths = deque(maxlen=self.capacity)
        self.count = 0
        self.map = {}
        self.plot = None
        self.clusters, self.plot = [], []

        self.Q_scheduler = Q_scheduler(cfg, obs_dim, action_dim)
        explore_Q, Qs, indices, embeddings = self.Q_scheduler.update_cluster(self.clusters)
        self.Qs = [explore_Q] + Qs
        self.embeddings = embeddings
        # temp trajectory storage
        ret = create_buffer(capacity=(self.max_episode_len, self.env_num), obs_dim=obs_dim, action_dim=action_dim, obs_hist_dim=obs_hist_dim, goal_obs_dim=goal_obs_dim, device=device)
        self.traj_state, self.traj_action, self.traj_next_state, self.traj_reward, self.traj_done,\
            self.traj_state_hist, self.traj_goal_state, self.traj_next_goal_state = ret
        self.traj_target_action = torch.empty_like(self.traj_action)
        # initialize all steps in an environment according to its index and number of timesteps (assuming worst case
        # of a new horizon at each step) to avoid merging consecutive horizons with the same ids
        env_offset = torch.arange(self.env_num, device=self.device).view(-1, 1) * self.max_episode_len
        self.traj_horizon_id = torch.zeros_like(self.traj_done).long() + env_offset
        self.replay_buffer = DiffusionReplayBuffer(capacity=capacity,
                              obs_dim=obs_dim,
                              action_dim=action_dim,
                              obs_hist_dim=obs_hist_dim,
                              goal_obs_dim=goal_obs_dim,
                              horizon_len=horizon_len,
                              device=device)

    @torch.no_grad()
    def add_to_buffer(self, obs, action, reward, next_obs, done, info, obs_hist=None, goal_obs=None, next_goal_obs=None, horizon_start_envs=[]):
        assert self.env_num == info['step'].shape[0]
        
        # NOTE: This buffer always receives a single time/env step of data, since the data is always being plugged in one step at a time.
        # The traj_ buffers are only used to fill in the temp_ buffers (all latest steps) and the replay buffer (only complete rollout steps).
        # The temp_ buffers have shape (total steps, dim) - steps from all envs concatenated together in total steps,
        # only the exploration (zero) mode adds some data from the temp buffers to the batch.
        self.temp_state, self.temp_action, self.temp_reward, self.temp_next_state, self.temp_done,\
            self.temp_state_hist, self.temp_goal_state, self.temp_next_goal_state = [], [], [], [], [], [], [], []
        self.temp_horizon_id = []
        # copy the obs, action, ..., into temp storage
        for env_id in range(self.env_num):
            self.traj_state[int(info['step'][env_id])-1][env_id] = obs[env_id].clone()
            self.traj_action[int(info['step'][env_id])-1][env_id] = action[env_id].clone()
            self.traj_target_action[int(info['step'][env_id])-1][env_id] = deepcopy(action[env_id])
            self.traj_reward[int(info['step'][env_id])-1][env_id] = reward[env_id].clone()
            self.traj_next_state[int(info['step'][env_id])-1][env_id] = next_obs[env_id].clone()
            self.traj_done[int(info['step'][env_id])-1][env_id] = done[env_id].clone()
            if self.traj_state_hist is not None and obs_hist is not None:
                self.traj_state_hist[int(info['step'][env_id])-1][env_id] = obs_hist[env_id].clone()
            if self.traj_goal_state is not None and goal_obs is not None:
                self.traj_goal_state[int(info['step'][env_id])-1][env_id] = goal_obs[env_id].clone()
            if self.traj_next_goal_state is not None and next_goal_obs is not None:
                self.traj_next_goal_state[int(info['step'][env_id])-1][env_id] = next_goal_obs[env_id].clone()

            if env_id in horizon_start_envs:
                self.traj_horizon_id[int(info['step'][env_id])-1:, env_id] = 1 + self.traj_horizon_id[int(info['step'][env_id])-1][env_id]

            self.temp_state.append(self.traj_state[:int(info['step'][env_id]), env_id].clone())
            self.temp_action.append(self.traj_action[:int(info['step'][env_id]), env_id].clone())
            self.temp_reward.append(self.traj_reward[:int(info['step'][env_id]), env_id].clone())
            self.temp_next_state.append(self.traj_next_state[:int(info['step'][env_id]), env_id].clone())
            self.temp_done.append(self.traj_done[:int(info['step'][env_id]), env_id].clone())
            if self.traj_state_hist is not None:
                self.temp_state_hist.append(self.traj_state_hist[:int(info['step'][env_id]), env_id].clone())
            if self.traj_goal_state is not None:
                self.temp_goal_state.append(self.traj_goal_state[:int(info['step'][env_id]), env_id].clone())
            if self.traj_next_goal_state is not None:
                self.temp_next_goal_state.append(self.traj_next_goal_state[:int(info['step'][env_id]), env_id].clone())
            
            new_temp_horizon_id = self.traj_horizon_id[:int(info['step'][env_id]), env_id].clone()
            if self.temp_horizon_id and (self.temp_horizon_id[-1][-1] == new_temp_horizon_id[0]):
                new_temp_horizon_id += 1
            self.temp_horizon_id.append(new_temp_horizon_id)

        self.temp_state = torch.cat(self.temp_state).reshape(-1, self.obs_dim)
        self.temp_action = torch.cat(self.temp_action).reshape(-1, self.action_dim)
        self.temp_reward = torch.cat(self.temp_reward).reshape(-1, 1)
        self.temp_next_state = torch.cat(self.temp_next_state).reshape(-1, self.obs_dim)
        self.temp_done = torch.cat(self.temp_done).reshape(-1, 1).bool()
        if self.temp_state_hist:
            self.temp_state_hist = torch.cat(self.temp_state_hist).reshape(-1, *self.obs_hist_dim)
        if self.temp_goal_state:
            self.temp_goal_state = torch.cat(self.temp_goal_state).reshape(-1, self.goal_obs_dim)
        if self.temp_next_goal_state:
            self.temp_next_goal_state = torch.cat(self.temp_next_goal_state).reshape(-1, self.goal_obs_dim)
        self.temp_horizon_id = torch.cat(self.temp_horizon_id).reshape(-1, 1).long()

        # if there is trajectory done
        if 'success' in info.keys():
            assert info['success'].shape[0] == self.env_num

            s_h = None
            g_s = None
            n_g_s = None
            for i in range(info['indices'].shape[0]):
                k = info['indices'][i].item()
                success = info['success'][k].item()
                # store full traj into buffer
                s = self.traj_state[:int(info['step'][k].item()), k].clone()
                a = self.traj_action[:int(info['step'][k].item()), k].clone()
                t_a = self.traj_target_action[:int(info['step'][k].item()), k].clone()
                r = self.traj_reward[:int(info['step'][k].item()), k].clone()
                n_s = self.traj_next_state[:int(info['step'][k].item()), k].clone()
                d = self.traj_done[:int(info['step'][k].item()), k].clone()
                if self.traj_state_hist is not None:
                    s_h = self.traj_state_hist[:int(info['step'][k].item()), k].clone()
                if self.traj_goal_state is not None:
                    g_s = self.traj_goal_state[:int(info['step'][k].item()), k].clone()
                if self.traj_next_goal_state is not None:
                    n_g_s = self.traj_next_goal_state[:int(info['step'][k].item()), k].clone()

                traj_horizon_id = self.traj_horizon_id[:int(info['step'][k].item()), k].clone()
                if self.horizon_len > 0:
                    _, horizon_counts = torch.unique_consecutive(traj_horizon_id, return_counts=True)
                    assert torch.all(horizon_counts <= self.horizon_len)
                
                if success != 0:
                    cur_traj = trajectory(self.count, s, success!=0, self.traj_obs_slice)
                    self.success.append(cur_traj)
                    self.lengths.append(s.shape[0])
                else:
                    cur_traj = trajectory(self.count, s, success!=0, self.traj_obs_slice)
                    self.unsuccess.append(cur_traj)
                    self.unsuccess_id.append(self.count)
                    assert len(self.unsuccess_id) == len(self.unsuccess)

                self.replay_buffer.add_to_buffer((s, a, t_a, r, n_s, d, s_h, g_s, n_g_s), self.count, traj_horizon_id)
                self.count += 1
        
        # empty temp traj storage
        if info['indices'].shape[0] != 0:
            self.traj_state[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.obs_dim)).to(self.device)
            self.traj_action[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.action_dim)).to(self.device)
            self.traj_target_action[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.action_dim)).to(self.device)
            self.traj_reward[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], 1)).to(self.device)
            self.traj_next_state[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.obs_dim)).to(self.device)
            self.traj_done[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], 1), dtype=torch.bool).to(self.device)
            if self.traj_state_hist is not None:
                self.traj_state_hist[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], *self.obs_hist_dim)).to(self.device)
            if self.traj_goal_state is not None:
                self.traj_goal_state[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.goal_obs_dim)).to(self.device)
            if self.traj_next_goal_state is not None:
                self.traj_next_goal_state[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], self.goal_obs_dim)).to(self.device)
            # initialize all steps in an environment according to its index and number of timesteps (assuming worst case
            # of a new horizon at each step) to avoid merging consecutive horizons with the same ids
            env_offset = info['indices'].view(-1, 1) * self.max_episode_len
            self.traj_horizon_id[:, info['indices']] = torch.zeros((self.max_episode_len, info['indices'].shape[0], 1), dtype=torch.long).to(self.device) + env_offset

    
    def update_cluster(self):
        self.clusters, self.success_id, self.plot = self.cluster()

        # update the Q functions
        if len(self.clusters) > 10:
            print("Num clusters:", len(self.clusters), "More than 10 clusters, consider as one")
            self.clusters = [self.success_id] 
            explore_Q, Qs, indices, embeddings = self.Q_scheduler.update_cluster(self.clusters)
        else:
            explore_Q, Qs, indices, embeddings = self.Q_scheduler.update_cluster(self.clusters)
            print("Num clusters:", len(self.clusters), "Indices:", indices)

        # balance the mode trajectories
        if len(self.clusters) != 0:
            maximum_length = self.capacity // (2 * len(self.clusters))
        for i in range(len(self.clusters)):
            if len(self.clusters[i]) > maximum_length:
                remove_idx = random.sample(self.clusters[i], len(self.clusters[i])-maximum_length)
                a = []
                for j in range(len(self.success)):
                    if self.success[j].id in remove_idx:
                        a.append(self.success[j])
                for k in a:
                    self.clusters[i].remove(k.id)
                    self.success_id.remove(k.id)
                    self.success.remove(k)
                self.replay_buffer.remove(remove_idx)
            assert len(self.success_id) == len(self.success)

        tt = [[] for _ in range(len(self.clusters))]
        for i in range(len(self.success)):
            for j in range(len(self.clusters)):
                if self.success[i].id in self.clusters[j]:
                    tt[j].append(self.success[i].length)
        
        # add unsuccess traj into the cluster
        self.unsuccess_clusters, self.unsuccess_plot = self.unsuccess_cluster()
        assert len(self.unsuccess_clusters) == len(self.clusters)
        if len(self.unsuccess_clusters) == 0:
            self.unsuccess_clusters = [deepcopy(self.unsuccess_id)]
            maximum_length = self.capacity
        for i in range(len(self.unsuccess_clusters)):
            if len(self.unsuccess_clusters[i]) > maximum_length:
                remove_idx = random.sample(self.unsuccess_clusters[i], len(self.unsuccess_clusters[i])-maximum_length)
                a = []
                for j in range(len(self.unsuccess)):
                    if self.unsuccess[j].id in remove_idx:
                        a.append(self.unsuccess[j])
                for k in a:
                    self.unsuccess_clusters[i].remove(k.id)
                    self.unsuccess_id.remove(k.id)
                    self.unsuccess.remove(k)
                self.replay_buffer.remove(remove_idx)
            assert len(self.unsuccess_id) == len(self.unsuccess)

        # the indices means the cluster rearrangement, also for the target actions
        # there is a one-to-one mapping between Q-cluster-target_actions
        self.replay_buffer.update_target_action_dim(indices)
        self.Qs = [explore_Q] + Qs
        self.embeddings = embeddings

    @torch.no_grad()
    def cluster(self):
        num_success = len(self.success)
        # only if there are at least two success trajectories then we can do cluster
        if num_success > 1:
            distance_mat = np.zeros((num_success, num_success))
            success_id, plot_traj = [], []
            for i in range(len(self.success)):
                success_id.append(self.success[i].id)
                plot_traj.append(self.success[i].get_slice())
                for j in range(len(self.success)):
                    # hashmap key
                    map_id_1 = str(self.success[i].id) + "+" + str(self.success[j].id)
                    map_id_2 = str(self.success[j].id) + "+" + str(self.success[i].id)
                    if distance_mat[i][j] != 0:
                        dis = distance_mat[i][j]
                    elif i == j:
                        dis = 0
                    elif map_id_1 not in self.map.keys():
                        avg_len = sum(self.lengths)/len(self.lengths)
                        if 'Orpheus' in self.cfg.env.name:
                            # TODO(clustering): why the static offset by 12, related to the maze coordinates?
                            # use four wheel velocities to do clustering
                            s1 = self.success[i].get_slice(target_len=avg_len if self.cfg.algo.use_downsampling else None)
                            s2 = self.success[j].get_slice(target_len=avg_len if self.cfg.algo.use_downsampling else None)
                        else:
                            # use 2d pos to do clustering
                            s1 = self.success[i].get_slice(target_len=avg_len if self.cfg.algo.use_downsampling else None) - 12
                            s2 = self.success[j].get_slice(target_len=avg_len if self.cfg.algo.use_downsampling else None) - 12
                        # compute DWT distance
                        dis = dtw_ndim.distance(s1, s2, use_c=True)
                        self.map[map_id_1] = dis
                        self.map[map_id_2] = dis
                    else:
                        assert self.map[map_id_1] == self.map[map_id_2]
                        dis = self.map[map_id_1]
                
                    distance_mat[i][j] = dis
                    distance_mat[j][i] = dis
            
            # convert distance matrix to condensed format
            distance_mat = squareform(distance_mat)
            # methods = ['average', 'centroid', 'single']
            Z = linkage(distance_mat, method='average')
            if self.cfg.algo.cluster_threshold is None:
                threshold = 0.7*max(Z[:,2])
            else:
                threshold = self.cfg.algo.cluster_threshold
            output = fcluster(Z, t=threshold, criterion='distance')
            num_clusters = len(set(output))
            clusters = []
            plot_clusters = []
            output = torch.tensor(output)
            count = 0
            for i in range(num_clusters):
                plot_idx = torch.where(output==i+1)[0]
                plot_clusters.append(plot_idx.tolist())
                # convert idx (e.g., [1, 1, 1, 2, 2, 2]) to actual idx in traj_buffer
                converted_idx = torch.tensor(success_id)[plot_idx].tolist()
                clusters.append(converted_idx)
                count += len(converted_idx)

            assert len(success_id) == count
        else:
            plot_traj, plot_clusters = [], []
            success_id, clusters = [], []
            Z = None
            for i in range(len(self.success)):
                success_id.append(self.success[i].id)
                clusters.append([self.success[i].id])
        
        return clusters, success_id, [plot_traj, plot_clusters, Z]

    @torch.no_grad()
    def sample_batch(self, batch_size, horizon=False, device=None):
        if device is None:
            device = self.device
       
        # define traj idx for each group
        groups = [self.success_id + list(self.unsuccess_id)]
        for i in range(len(self.clusters)):
            groups.append(self.clusters[i] + self.unsuccess_clusters[i])
        
        # determine batch_size for each group
        if batch_size % len(groups) != 0:
            batch_sizes = [batch_size // len(groups) for i in range(len(groups))]
            batch_sizes[0] = batch_sizes[0] + batch_size % len(groups)
        else:
            batch_sizes = [batch_size // len(groups) for i in range(len(groups))]
        if horizon:
            #NOTE: We must make sure that each group batch is large enough to hold at least one horizon worth of data
            # and two horizons for the exploratory group (assuming a 50/50 split in the limit).
            assert (batch_sizes[0] // (2 * self.horizon_len)) != 0
            assert np.all((np.array(batch_sizes) // self.horizon_len) != 0)
        assert sum(batch_sizes) == batch_size
        assert len(self.Qs) == len(groups)
        assert len(self.Qs) == len(self.embeddings)
        if self.replay_buffer.buf_target_action is not None:
            assert len(self.Qs) == self.replay_buffer.buf_target_action.shape[0]
        data_list = []
        for i in range(len(groups)):
            data, indices = self.add_temp_data(batch_sizes[i], groups[i], i, if_add_temp=i==0, horizon=horizon, device=device)
            cur = {
                    "Q": self.Qs[i],
                    "batch": data,
                    "indices": indices,
                    "embedding": self.embeddings[i],
                    }
            data_list.append(cur)
        return data_list

    def add_temp_data(self, batch_size, cluster_idx, target_idx, if_add_temp=True, horizon=False, device=None):
        temp_size = self.temp_state.shape[0]
        buffer_size = self.replay_buffer.get_buffer_size(cluster_idx)
        if if_add_temp:
            b_temp = int((temp_size / (temp_size + buffer_size)) * batch_size)
            if horizon:
                b_temp = max(b_temp, self.horizon_len)
        else:
            b_temp = 0
        b_sample = batch_size - b_temp
        states = []
        actions = []
        target_actions = []
        rewards = []
        next_states = []
        dones = []
        states_hist = []
        goal_states = []
        next_goal_states = []
        horizon_ids = []
        if b_sample != 0:
            if horizon:
                assert (b_sample // self.horizon_len) != 0
            data, sample_indices = self.replay_buffer.sample_batch(b_sample, cluster_idx, target_idx, horizon=horizon)
            states.append(data[0])
            actions.append(data[1])
            target_actions.append(data[2])
            rewards.append(data[3])
            next_states.append(data[4])
            dones.append(data[5])
            if data[6] is not None:
                states_hist.append(data[6])
            if data[7] is not None:
                goal_states.append(data[7])
            if data[8] is not None:
                next_goal_states.append(data[8])
            if data[9] is not None:
                horizon_ids.append(data[9])
        else:
            sample_indices = None
        if b_temp != 0:
            horizon_id = None
            if horizon:
                assert (b_temp // self.horizon_len) != 0
                indices, horizon_id = get_horizon_batch_indices(self.temp_horizon_id, b_temp, self.horizon_len)
            else:
                indices = torch.randint(self.temp_state.shape[0], size=(b_temp,), device=self.device)
            states.append(self.temp_state[indices])
            actions.append(self.temp_action[indices])
            target_actions.append(self.temp_action[indices])
            rewards.append(self.temp_reward[indices])
            next_states.append(self.temp_next_state[indices])
            dones.append(self.temp_done[indices])
            if isinstance(self.temp_state_hist, torch.Tensor):
                states_hist.append(self.temp_state_hist[indices])
            if isinstance(self.temp_goal_state, torch.Tensor):
                goal_states.append(self.temp_goal_state[indices])
            if isinstance(self.temp_next_goal_state, torch.Tensor):
                next_goal_states.append(self.temp_next_goal_state[indices])
            if horizon_id is not None:
                if horizon_ids and (horizon_ids[-1][-1] == horizon_id[0]):
                    horizon_id += 1
                horizon_ids.append(horizon_id)
        
        return (
            torch.cat(states).to(device),
            torch.cat(actions).to(device),
            torch.cat(target_actions).to(device),
            torch.cat(rewards).to(device),
            torch.cat(next_states).to(device),
            torch.cat(dones).to(device).float(),
            # NOTE: Optional new trajectory elements.
            torch.cat(states_hist).to(device) if states_hist else None,
            torch.cat(goal_states).to(device) if goal_states else None,
            torch.cat(next_goal_states).to(device) if next_goal_states else None,
            torch.cat(horizon_ids).to(device) if horizon_ids else None
        ), sample_indices

    @torch.no_grad()
    def update_target_action(self, data_list):
        Qs = []
        for i in range(len(data_list)):
            data = data_list[i]
            if data["indices"] is not None:
                self.replay_buffer.update_target_action(data["new_action"][:data["indices"].shape[0]], data["indices"], i)
            Qs.append(data["Q"])
        self.Q_scheduler.update_Qs(Qs[0], Qs[1:])

    def unsuccess_cluster(self):
        unsuccess_clusters = [[] for i in range(len(self.clusters))]
        plot_traj = []
        plot_clusters = [[] for i in range(len(self.clusters))]
        for i in range(len(self.unsuccess)):
            min_dis = None
            belong_group = None
            for j in range(len(self.clusters)):
                if len(self.clusters[j]) < 3:
                    sample_len = len(self.clusters[j])
                else:
                    sample_len = 3
                sample_idx = random.sample(self.clusters[j], sample_len)
                total_dis = 0
                for k in sample_idx:
                    cur_success = self.success[self.success_id.index(k)]
                    assert cur_success.id == k
                    # hashmap key
                    map_id_1 = str(cur_success.id) + "+" + str(self.unsuccess[i].id)
                    map_id_2 = str(self.unsuccess[i].id) + "+" + str(cur_success.id)
                    if map_id_1 not in self.map.keys():
                        if "Orpheus" in self.cfg.env.name:
                            # use four wheels velocities to do clustering
                            # TODO(clustering): why the static offset by 12, related to the maze coordinates?
                            s1 = cur_success.get_slice()
                            s2 = self.unsuccess[i].get_slice()
                        else:
                            # use 2d pos to do clustering
                            s1 = cur_success.get_slice() - 12
                            s2 = self.unsuccess[i].get_slice() - 12
                        # compute DWT distance
                        dis = dtw_ndim.distance(s1, s2, use_c=True)
                        self.map[map_id_1] = dis
                        self.map[map_id_2] = dis
                    else:
                        assert self.map[map_id_1] == self.map[map_id_2]
                        dis = self.map[map_id_1]
                    total_dis += dis
                
                total_dis = total_dis / sample_len
                if min_dis is None:
                    min_dis = total_dis
                    belong_group = j
                elif total_dis < min_dis:
                    min_dis = total_dis
                    belong_group = j
            
            if belong_group is not None:
                unsuccess_clusters[belong_group].append(self.unsuccess[i].id)
                plot_clusters[belong_group].append(i)
                plot_traj.append(self.unsuccess[i].get_slice())
            else:
                assert len(self.clusters) == 0
        return unsuccess_clusters, [plot_traj, plot_clusters]


class trajectory:
    def __init__(self, traj_id: int, state, success=bool, traj_obs_slice=(0,2)):
        self.id = traj_id
        self.state = state[:, traj_obs_slice[0]:traj_obs_slice[1]]
        self.length = state.shape[0]
        self.success = success

    def get_slice(self, target_len=None):
        # return numpy for fast distance computation
        if target_len is None:
            return self.state.cpu().numpy().astype(np.double)
        else:
            return self.downsample(target_len).cpu().numpy().astype(np.double)
        
    def downsample(self, target_len):
        indices = torch.linspace(0, self.state.shape[0]-1, steps=int(target_len)).long()
        return self.state[indices]
    

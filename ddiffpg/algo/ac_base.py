import inspect
from dataclasses import dataclass
from typing import Any, Tuple

import torch
from omegaconf.dictconfig import DictConfig
from torch.nn.utils import clip_grad_norm_

from ddiffpg.utils.common import load_class_from_path
from ddiffpg.models import model_name_to_path
from ddiffpg.utils.common import Tracker
from ddiffpg.utils.torch_util import RunningMeanStd
from ddiffpg.models.gpt2 import GPTConfig
from ddiffpg.utils.schedule_util import CosineWarmupSchedule


@dataclass
class ActorCriticBase:
    env: Any
    cfg: DictConfig

    def __post_init__(self):
        torch.set_float32_matmul_precision("high")

        if self.cfg.algo.fused_adam_w is None:
            fused_available = 'fused' in inspect.signature(torch.optim.AdamW).parameters
            self.cfg.algo.fused_adam_w = fused_available and 'cuda' in self.cfg.device
        if self.cfg.algo.fused_adam is None:
            fused_available = 'fused' in inspect.signature(torch.optim.Adam).parameters
            self.cfg.algo.fused_adam = fused_available and 'cuda' in self.cfg.device

        self.obs = None
        self.obs_hist = None
        self.obs_dim = self.env.observation_space.shape[0]
        self.obs_hist_dim: Tuple[int, int] = (0, 0)
        if self.cfg.use_obs_history:
            self.obs_hist_dim = (self.env.observation_tracker.shape[1], self.env.observation_tracker.shape[2])
        self.goal_obs_dim = self.env.goal_observation_space.shape[0]
        self.action_dim = self.env.action_space.shape[0]
        self.max_episode_len = self.env.max_episode_length
        self.actor_lr = self.cfg.algo.actor_lr
        act_class = load_class_from_path(self.cfg.algo.act_class,
                                         model_name_to_path[self.cfg.algo.act_class])
        cri_class = load_class_from_path(self.cfg.algo.cri_class,
                                         model_name_to_path[self.cfg.algo.cri_class])

        act_use_lr_scheduler: bool = False
        gpt_config = None
        gpt_encoder_config = gpt_decoder_config = None
        if self.cfg.algo.name in ["DTDiffPG", "TDIPO"]:
            assert self.cfg.algo.gpt_encoder.use_gpt_init == self.cfg.algo.gpt_decoder.use_gpt_init
            if self.cfg.algo.gpt_encoder.use_gpt_init:
                act_use_lr_scheduler = True
            gpt_encoder_config=GPTConfig(
                block_size=self.cfg.observation_history_len,
                n_layer=self.cfg.algo.gpt_encoder.n_layer,
                n_head=self.cfg.algo.gpt_encoder.n_head,
                n_embd=self.cfg.algo.gpt_encoder.n_embd,
                dropout=self.cfg.algo.gpt_encoder.dropout,
                bias=self.cfg.algo.gpt_encoder.bias,
                weight_decay=self.cfg.algo.gpt_encoder.weight_decay,
                use_gpt_init=self.cfg.algo.gpt_encoder.use_gpt_init,
            )
            gpt_decoder_config=GPTConfig(
                block_size=self.cfg.algo.horizon_len,
                n_layer=self.cfg.algo.gpt_decoder.n_layer,
                n_head=self.cfg.algo.gpt_decoder.n_head,
                n_embd=self.cfg.algo.gpt_decoder.n_embd,
                dropout=self.cfg.algo.gpt_decoder.dropout,
                bias=self.cfg.algo.gpt_decoder.bias,
                weight_decay=self.cfg.algo.gpt_decoder.weight_decay,
                use_gpt_init=self.cfg.algo.gpt_encoder.use_gpt_init,
            )
        else:
            if self.cfg.use_obs_history:
                if self.cfg.algo.gpt.use_gpt_init:
                    act_use_lr_scheduler = True
                gpt_config=GPTConfig(
                    block_size=self.cfg.observation_history_len,
                    n_layer=self.cfg.algo.gpt.n_layer,
                    n_head=self.cfg.algo.gpt.n_head,
                    n_embd=self.cfg.algo.gpt.n_embd,
                    dropout=self.cfg.algo.gpt.dropout,
                    bias=self.cfg.algo.gpt.bias,
                    weight_decay=self.cfg.algo.gpt.weight_decay,
                    use_gpt_init=self.cfg.algo.gpt.use_gpt_init,
                )

        if self.cfg.algo.name == "DTDiffPG":
            assert gpt_encoder_config is not None and gpt_decoder_config is not None
            self.actor = act_class(self.obs_dim, self.action_dim, self.cfg.algo.embedding_dim, self.cfg.diffusion.diffusion_iter,
                                   gpt_decoder_config, gpt_encoder_config, self.cfg.algo.target_horizon_len,
                                   mlp_encoder=self.cfg.algo.mlp_encoder, predict_only_future_actions=self.cfg.algo.predict_only_future_actions,
                                   adaptive_layer_norm=self.cfg.algo.adaptive_layer_norm, device=self.cfg.device).to(self.cfg.device)
        elif self.cfg.algo.name == "TDIPO":
            assert gpt_encoder_config is not None and gpt_decoder_config is not None
            self.actor = act_class(self.obs_dim, self.action_dim, 0, self.cfg.diffusion.diffusion_iter,
                                   gpt_decoder_config, gpt_encoder_config, self.cfg.algo.target_horizon_len,
                                   mlp_encoder=self.cfg.algo.mlp_encoder, predict_only_future_actions=self.cfg.algo.predict_only_future_actions,
                                   adaptive_layer_norm=self.cfg.algo.adaptive_layer_norm, device=self.cfg.device).to(self.cfg.device)
        elif self.cfg.algo.name == "DDiffPG":
            self.actor = act_class(self.obs_dim, self.action_dim, self.cfg.algo.embedding_dim, self.cfg.diffusion.diffusion_iter,
                                   gpt_config=gpt_config, device=self.cfg.device).to(self.cfg.device)
        elif self.cfg.algo.name == "DIPO":
            self.actor = act_class(self.obs_dim, self.action_dim, 0, self.cfg.diffusion.diffusion_iter,
                                   gpt_config=gpt_config, device=self.cfg.device).to(self.cfg.device)
        elif self.cfg.algo.name == "DiffQ":
            self.actor = act_class(state_dim=self.obs_dim, action_dim=self.action_dim, max_action=1.0,
                              beta_schedule="vp", n_timesteps=self.cfg.diffusion.diffusion_iter,
                              gpt_config=gpt_config, device=self.cfg.device).to(self.cfg.device)
        elif self.cfg.algo.name == "ConsistAC":
            self.actor = act_class(state_dim=self.obs_dim, action_dim=self.action_dim, max_action=1.0,
                                n_timesteps=self.cfg.diffusion.diffusion_iter, loss_type="pseudo_huber" if self.cfg.algo.improved_ct else "l2",
                                gpt_config=gpt_config, device=self.cfg.device).to(self.cfg.device)
        else:
            self.actor = act_class(self.obs_dim, self.action_dim, gpt_config=gpt_config, device=self.cfg.device).to(self.cfg.device)
        if self.cfg.algo.use_compilation:
            self.actor.compile()

        if self.cfg.algo.cri_class == "DistributionalDoubleQ":
            self.critic = cri_class(self.obs_dim, self.action_dim,
                                    v_min=self.cfg.algo.v_min,
                                    v_max=self.cfg.algo.v_max,
                                    num_atoms=self.cfg.algo.num_atoms,
                                    device=self.cfg.device).to(self.cfg.device)
        else:
            self.critic = cri_class(self.obs_dim, self.action_dim, device=self.cfg.device).to(self.cfg.device)
        if self.cfg.algo.use_compilation:
            self.critic.compile()

        self.actor_optimizer = torch.optim.AdamW(self.actor.configured_parameters(), self.cfg.algo.actor_lr, fused=self.cfg.algo.fused_adam_w)
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), self.cfg.algo.critic_lr, fused=self.cfg.algo.fused_adam_w)
        self.return_tracker = Tracker(self.cfg.algo.tracker_len)
        self.step_tracker = Tracker(self.cfg.algo.tracker_len)
        self.current_returns = torch.zeros(self.cfg.num_envs, dtype=torch.float32, device=self.cfg.device)
        self.current_lengths = torch.zeros(self.cfg.num_envs, dtype=torch.float32, device=self.cfg.device)

        self.device = torch.device(self.cfg.device)

        if self.cfg.algo.obs_norm:
            self.obs_rms = RunningMeanStd(shape=self.obs_dim, device=self.device)
        else:
            self.obs_rms = None
        
        self.act_lr_scheduler = None
        if act_use_lr_scheduler:
            self.act_lr_scheduler = CosineWarmupSchedule(warmup_steps=self.cfg.algo.actor_lr_warmup_steps,
                                                         max_steps=self.cfg.max_step,
                                                         min_val=0.1 * self.cfg.algo.actor_lr,
                                                         max_val=self.cfg.algo.actor_lr)

    def reset_agent(self, seed=None):
        self.obs, self.obs_hist = self.env.reset(seed=seed)

    def update_tracker(self, reward, done):
        self.current_returns += reward
        self.current_lengths += 1
        env_done_indices = torch.where(done)[0]
        cumu_return = self.current_returns[env_done_indices]
        self.return_tracker.update(cumu_return)
        step = self.current_lengths.clone()
        self.step_tracker.update(self.current_lengths[env_done_indices])
        self.current_returns[env_done_indices] = 0
        self.current_lengths[env_done_indices] = 0
        return {'indices': env_done_indices,
                'cumulative_reward': cumu_return,
                'step': step}

    #TODO(amp-grad-scaler): Inspect if we should also use gradient scaling when amp autocasting is enabled,
    # and if we are actually realizing the benefits of amp and model compilation.
    # https://docs.pytorch.org/tutorials/recipes/recipes/amp_recipe.html
    # https://docs.pytorch.org/docs/stable/notes/amp_examples.html#amp-examples
    def optimizer_update(self, optimizer, objective):
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        if self.cfg.algo.max_grad_norm is not None:
            grad_norm = clip_grad_norm_(parameters=(p for g in optimizer.param_groups for p in g["params"]),
                                        max_norm=self.cfg.algo.max_grad_norm)
        else:
            grad_norm = None
        optimizer.step()
        return grad_norm
    
    def get_noise_std(self):
        if self.noise_scheduler is None:
            return self.cfg.algo.noise.std_max
        else:
            return self.noise_scheduler.val()
        
    def update_noise(self):
        if self.noise_scheduler is not None:
            self.noise_scheduler.step()
    
    def update_actor_lr(self, step):
        if self.act_lr_scheduler is not None:
            self.actor_lr = self.act_lr_scheduler.val(step)
            for param_group in self.actor_optimizer.param_groups:
                if 'lr_schedule' in param_group and param_group['lr_schedule']:
                    param_group['lr'] = self.actor_lr

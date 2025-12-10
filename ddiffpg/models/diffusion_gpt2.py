import torch
import math
import torch.nn as nn
import numpy as np
from collections.abc import Sequence
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from ddiffpg.models.diffusion_mlp import SinusoidalPosEmb


class DiffusionTransformer(nn.Module):
    def __init__(
        self,
        config,
        condition_config,
        condition_input_dim,
        embedded_condition_input_dim,
        input_dim,
        output_dim,
        embedding_dropout=0.0,
        mlp_encoder=False,
    ) -> None:
        super().__init__()
        assert config.block_size is not None
        assert condition_config.block_size is not None
        assert config.n_embd == condition_config.n_embd

        self.config = config
        # extra diffusion time step token, extra mode embedded observation token
        self.n_extra_tokens = 2
        condition_config.block_size += self.n_extra_tokens
        self.condition_config = condition_config

        self.in_proj = nn.Linear(input_dim, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)

        self.in_proj_cond = nn.Linear(condition_input_dim, config.n_embd)
        self.in_proj_cond_emb = nn.Linear(embedded_condition_input_dim, config.n_embd)
        self.wpe_cond = nn.Embedding(condition_config.block_size, config.n_embd)

        self.time_emb = SinusoidalPosEmb(config.n_embd)

        # NOTE: Specifying an additional dropout after embedding merging (as done in diffusion_policy)
        self.drop = nn.Dropout(embedding_dropout)

        if mlp_encoder:
            self.mlp_encoder = nn.Sequential(
                nn.Linear(config.n_embd, 4 * config.n_embd),
                nn.Mish(),
                nn.Linear(4 * config.n_embd, config.n_embd),
            )
            self.transformer_encoder = None
        else:
            self.mlp_encoder = None
            self.transformer_encoder = nn.TransformerEncoder(
                encoder_layer=nn.TransformerEncoderLayer(
                    d_model=config.n_embd,
                    nhead=condition_config.n_head,
                    dim_feedforward=4 * config.n_embd,
                    dropout=condition_config.dropout,
                    bias=condition_config.bias,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                ),
                num_layers=condition_config.n_layer,
                enable_nested_tensor=False,
            )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer=nn.TransformerDecoderLayer(
                d_model=config.n_embd,
                nhead=config.n_head,
                dim_feedforward=4 * config.n_embd,
                dropout=config.dropout,
                bias=config.bias,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            num_layers=config.n_layer,
        )
        assert self.mlp_encoder is not None or self.transformer_encoder is not None, (
            "Missing encoder module."
        )
        assert (
            not self.mlp_encoder is not None and self.transformer_encoder is not None
        ), "Multiple encoder modules specified."

        # NOTE: Creating the regular target causal mask manually due to conflicting expectations of mask and is_causal.
        # The final downstream scaled_dot_product_attention(...) call with causal=True would create the correct causal
        # mask automatically actually should assert that mask=None if causal=True:
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html.
        # But the upstream multi_head_attention_forward(...) first performs a conflicting assertion for mask=not None if causal=True
        # and then proceeds to delete the mask anyway before calling scaled_dot_product_attention(...):
        # https://github.com/pytorch/pytorch/issues/122660.
        mask = (
            ~torch.tril(torch.ones(config.block_size, config.block_size)).bool()
        ).float()
        mask = mask.masked_fill(mask == 1, float("-inf"))
        self.register_buffer("mask", mask)
        # NOTE: Creating a manual memory causal mask with the additional pre-pended diffusion time token as per diffusion_policy.
        # Adding an additional extra token for the mode embedded observation.
        t, s = torch.meshgrid(
            torch.arange(config.block_size),
            torch.arange(condition_config.block_size),
            indexing="ij",
        )
        mask = (~(t >= (s - self.n_extra_tokens))).float()
        mask = mask.masked_fill(mask == 1, float("-inf"))
        self.register_buffer("memory_mask", mask)

        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, output_dim, bias=config.bias)

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        if self.transformer_encoder is not None:
            for pn, p in self.transformer_encoder.named_parameters():
                if pn.endswith("out_proj.weight") or pn.endswith("linear2.weight"):
                    torch.nn.init.normal_(
                        p, mean=0.0, std=0.02 / math.sqrt(2 * condition_config.n_layer)
                    )
        for pn, p in self.transformer_decoder.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("linear2.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(
                module.weight, mean=0.0, std=1 / np.sqrt(self.config.n_embd)
            )
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(
                module.weight, mean=0.0, std=1 / np.sqrt(self.config.n_embd)
            )
        # NOTE: The input projections in nn.MultiheadAttention are registered as separate parameters
        # instead of nn.Linear modules
        elif isinstance(module, nn.MultiheadAttention):
            weight_names = [
                "in_proj_weight",
                "q_proj_weight",
                "k_proj_weight",
                "v_proj_weight",
            ]
            for name in weight_names:
                weight = getattr(module, name)
                if weight is not None:
                    torch.nn.init.normal_(
                        weight,
                        mean=0.0,
                        std=1 / np.sqrt(self.config.n_embd),
                    )
            bias_names = ["in_proj_bias", "bias_k", "bias_v"]
            for name in bias_names:
                bias = getattr(module, name)
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, x, t, cond, cond_emb):
        # x is shape (B, T, action)
        B, T, _ = x.shape
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        )
        # cond is shape (B, Tc, obs)
        Bc, Tc, _ = cond.shape
        assert Tc <= (self.condition_config.block_size - self.n_extra_tokens), (
            f"Cannot forward sequence of length {Tc}, block size is only {self.condition_config.block_size - self.n_extra_tokens}"
        )
        # t is shape (B,)
        Bt = t.shape[0]
        assert B == Bc == Bt, (
            f"Cannot forward, batch size mismatch, input: {B}, condition: {Bc}, time: {Bt}"
        )
        # forward diffusion time step embedding
        t = self.time_emb(t).unsqueeze(1)  # shape (B, 1, n_embd)
        # forward projection of input actions into n_embd
        x = self.in_proj(x)  # shape (B, T, n_embd)
        # forward projection of condition observations into n_embd
        cond = self.in_proj_cond(cond)  # shape (B, Tc, n_embd)
        # forward projection of mode embedded condition observation into n_embd
        cond_emb = self.in_proj_cond_emb(cond_emb).unsqueeze(1)  # shape (B, 1, n_embd)
        # prepend the extra diffusion time step and mode embedded observation tokens to condition
        cond = torch.cat([t, cond_emb, cond], dim=1)  # shape (B, Tc+n, n_embd)

        # forward the condition position embeddings
        pos = torch.arange(
            0, Tc + self.n_extra_tokens, dtype=torch.long, device=cond.device
        )  # shape (Tc+n)
        pos_emb = self.wpe_cond(pos)  # shape (Tc+n, n_embd)
        # forward the additional embedding dropout (as in diffusion_policy)
        cond = self.drop(cond + pos_emb)  # shape (B, Tc+n, n_embd)
        # forward the blocks of the condition encoder (transformer or mlp)
        if self.mlp_encoder is not None:
            cond = self.mlp_encoder(cond)
        elif self.transformer_encoder is not None:
            cond = self.transformer_encoder(cond, mask=None, is_causal=False)
        # shape (B, Tc+n, n_embd)

        # forward the input position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device)  # shape (T)
        pos_emb = self.wpe(pos)  # shape (T, n_embd)
        # forward the additional embedding dropout (as in diffusion_policy)
        x = self.drop(x + pos_emb)  # shape (B, T, n_embd)
        # forward the blocks of the transformer decoder
        x = self.transformer_decoder(
            x,
            cond,
            tgt_mask=self.mask[:, :T],  # this mask will not actually be used by SDPA
            tgt_is_causal=True,
            memory_mask=self.memory_mask[:, : Tc + self.n_extra_tokens],
            memory_is_causal=False,
        )  # shape (B, T, n_embd)

        # forward the final layernorm and projection to output
        x = self.ln_f(x)  # shape (B, T, n_embd)
        return self.lm_head(x)  # shape (B, T, out_dim)

    # gpt-3 parameter weight decay configuration
    def _configure_parameter_decay(self, module, weight_decay):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in module.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        # create optim groups. Any parameter that is 2D will be weight decayed, otherwise no.
        # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't
        # TODO: diffusion_policy actually disables decay on embeddings as well.
        decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        return optim_groups

    def configure_parameter_decay(self):
        transformer_params = []
        transformer_ignore = []
        if self.mlp_encoder is None and self.condition_config.use_weight_decay:
            transformer_params.extend(
                self._configure_parameter_decay(
                    self.transformer_encoder, self.condition_config.weight_decay
                )
            )
            transformer_ignore.append("transformer_encoder")
        if self.config.use_weight_decay:
            transformer_params.extend(
                self._configure_parameter_decay(
                    self.transformer_decoder, self.config.weight_decay
                )
            )
            transformer_ignore.append("transformer_decoder")
        if transformer_params:
            params = transformer_params
            params.append(
                {
                    "params": [
                        p
                        for pn, p in self.named_parameters()
                        if not any(name in pn for name in transformer_ignore)
                    ]
                }
            )
            # NOTE: Make sure we didn't exclude any parameters.
            assert sum(p.numel() for group in params for p in group["params"]) == sum(
                p.numel() for p in self.parameters()
            )
            return params
        return self.parameters()


class DiffusionTransformerPolicy(nn.Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        embedding_dim,
        diffusion_iter,
        gpt_config,
        gpt_condition_config,
        target_action_horizon,
        num_mode=0,
        tau1=0.4,
        tau2=0.9,
        noise_min=0.0,
        noise_max=0.25,
        noise_type="mixed",
        psi=1.0,
        embedding_dropout=0,
        # energy=False,
        mlp_encoder=False,
        predict_only_future_actions=False,
        device="cuda",
    ):
        super().__init__()
        if isinstance(state_dim, Sequence):
            state_dim = state_dim[0]
        self.state_dim = state_dim
        self.embedded_state_dim = state_dim + embedding_dim
        self.action_dim = action_dim
        self.diffusion_iter = diffusion_iter
        self.action_horizon = gpt_config.block_size
        self.state_history = gpt_condition_config.block_size
        self.action_target_horizon = (
            target_action_horizon
            if not predict_only_future_actions
            else self.action_horizon
        )
        self.predict_only_future_actions = predict_only_future_actions
        self.device = device

        assert self.action_target_horizon <= self.action_horizon
        if not predict_only_future_actions:
            assert self.state_history <= self.action_horizon
            assert self.action_target_horizon <= (
                self.action_horizon - self.state_history + 1
            )

        # init network
        self.net = DiffusionTransformer(
            gpt_config,
            gpt_condition_config,
            condition_input_dim=state_dim + num_mode,
            embedded_condition_input_dim=state_dim + embedding_dim + num_mode,
            input_dim=action_dim + num_mode,
            output_dim=action_dim + num_mode,
            embedding_dropout=embedding_dropout,
            mlp_encoder=mlp_encoder,
        )
        # TODO: probably not usable with transformer
        # if energy:
        #     self.net = EBMDiffusionModel(self.net).to(self.device)

        # init noise scheduler
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=self.diffusion_iter,
            beta_schedule="squaredcos_cap_v2",
            # clip output to [-1,1] to improve stability
            clip_sample=True,
            prediction_type="epsilon",
        )

        # noise related parameters
        self.tau1 = tau1
        self.tau2 = tau2
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.noise_type = noise_type
        self.psi = psi
        self.rescale = True

    def forward(self, x, x_hist, sample=True, add_noise=False):
        return self.get_actions(x, x_hist, sample=sample, add_noise=add_noise)

    def add_noise(self, t, state):
        t = max(min(t / self.diffusion_iter, 1.0), 0.0)

        # compute gamma
        if t <= self.tau1:
            gamma = 1.0
        elif t >= self.tau2:
            gamma = 0.0
        else:
            gamma = (self.tau2 - t) / (self.tau2 - self.tau1)

        # get state mean and std for rescale purpose
        state_mean, state_std = (
            torch.mean(state, dim=-1, keepdim=True).to(state.device),
            torch.std(state, dim=-1, keepdim=True).to(state.device),
        )

        # get noise scale
        if self.noise_type == "mixed":
            noise_scale = torch.linspace(
                self.noise_min, self.noise_max, state.shape[0]
            ).to(state.device)
        elif self.noise_type == "fixed":
            noise_scale = self.noise_max
        else:
            raise NotImplementedError

        state = np.sqrt(gamma) * state + noise_scale.unsqueeze(-1) * np.sqrt(
            1 - gamma
        ) * torch.randn_like(state).to(state.device)

        if self.rescale:
            state_scaled = (
                state - torch.mean(state, dim=-1, keepdim=True)
            ) / torch.std(state, dim=-1, keepdim=True) * state_std + state_mean
            if not torch.isnan(state_scaled).any():
                state = self.psi * state_scaled + (1 - self.psi) * state
            else:
                print("Warning: NaN encountered in rescaling")
        return state

    def get_actions(self, state, state_hist, sample=True, add_noise=False):
        B = state.shape[0]
        # init action from Guassian noise
        noisy_actions = torch.randn(
            (B, self.action_horizon, self.action_dim), device=self.device
        )
        # init scheduler
        self.noise_scheduler.set_timesteps(self.diffusion_iter)

        for k in self.noise_scheduler.timesteps:
            # predict noise
            timesteps = torch.ones(B, device=self.device) * k

            if add_noise:
                state = self.add_noise(k, state)
                state_hist = self.add_noise(k, state_hist)

            noise_pred = self.net(noisy_actions, timesteps, state_hist, state)
            if sample:
                noise_pred = noise_pred.detach()

            # inverse diffusion step (remove noise)
            noisy_actions = self.noise_scheduler.step(
                model_output=noise_pred, timestep=k, sample=noisy_actions
            ).prev_sample
            if sample:
                noisy_actions = noisy_actions.detach()

        return noisy_actions

    def get_loss(self, state, actions, state_hist, noise=None, timesteps=None):
        B = actions.shape[0]
        # sample noise to add to actions
        if noise is None:
            noise = torch.randn_like(actions, device=self.device)

        # sample a diffusion iteration for each data point
        if timesteps is None:
            timesteps = torch.randint(
                0,
                self.noise_scheduler.config.num_train_timesteps,
                (B,),
                device=self.device,
            ).long()

        # add noise at each diffusion iteration
        # (this is the forward diffusion process)
        noisy_action = self.noise_scheduler.add_noise(actions, noise, timesteps)

        # predict the noise residual
        noise_pred = self.net(noisy_action, timesteps, state_hist, state)

        # L2 loss
        loss = nn.functional.mse_loss(noise_pred, noise)
        return loss

    def configure_parameter_decay(self):
        params = self.net.configure_parameter_decay()
        if isinstance(params, list):
            # NOTE: Make sure we didn't exclude any parameters.
            assert sum(p.numel() for group in params for p in group["params"]) == sum(
                p.numel() for p in self.parameters()
            )
        return params

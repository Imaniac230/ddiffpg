import torch
import math
import torch.nn as nn
import numpy as np
from copy import deepcopy
from collections.abc import Sequence
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from ddiffpg.models.diffusion_mlp import SinusoidalPosEmb


# Cross-attention transformer following diffusion_policy:
# https://github.com/real-stanford/diffusion_policy


class DiffusionCrossAttentionTransformer(nn.Module):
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
        assert config.use_gpt_init == condition_config.use_gpt_init

        self.config = config
        # extra diffusion time step token, extra mode embedded observation token
        self.n_extra_tokens = 2
        condition_config.block_size += self.n_extra_tokens
        self.condition_config = condition_config

        # action projection and position embeddings
        self.in_proj = nn.Linear(input_dim, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)

        # condition projection and position embeddings
        self.in_proj_cond = nn.Linear(condition_input_dim, config.n_embd)
        self.in_proj_cond_emb = nn.Linear(embedded_condition_input_dim, config.n_embd)
        self.wpe_cond = nn.Embedding(condition_config.block_size, config.n_embd)

        # diffusion timestep embedding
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
                    activation=nn.GELU(),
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
                activation=nn.GELU(),
                batch_first=True,
                norm_first=True,
            ),
            num_layers=config.n_layer,
        )
        assert self.mlp_encoder is not None or self.transformer_encoder is not None, (
            "Missing encoder module."
        )
        assert not (
            self.mlp_encoder is not None and self.transformer_encoder is not None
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

        # final output action projection
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, output_dim, bias=config.bias)

        if config.use_gpt_init:
            # init all weights
            self.apply(self._init_weights)
            # apply special scaled init to the residual projections, per GPT-2 paper
            if self.transformer_encoder is not None:
                for pn, p in self.transformer_encoder.named_parameters():
                    if pn.endswith("out_proj.weight") or pn.endswith("linear2.weight"):
                        torch.nn.init.normal_(
                            p,
                            mean=0.0,
                            std=0.02 / math.sqrt(2 * condition_config.n_layer),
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
            for weight in (
                module.in_proj_weight,
                module.q_proj_weight,
                module.k_proj_weight,
                module.v_proj_weight,
            ):
                if weight is not None:
                    torch.nn.init.normal_(
                        weight,
                        mean=0.0,
                        std=1 / np.sqrt(self.config.n_embd),
                    )
            for bias in (module.in_proj_bias, module.bias_k, module.bias_v):
                if bias is not None:
                    torch.nn.init.zeros_(bias)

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

    # gpt-3 parameter weight decay and betas configuration
    def _configured_parameters(
        self, module_names, gpt_init, weight_decay, betas=(0.9, 0.95)
    ):
        # start with all of the candidate parameters (that require grad)
        param_dict = dict()
        for name in module_names:
            param_dict.update(
                {name + "." + pn: p for pn, p in getattr(self, name).named_parameters()}
            )
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        if gpt_init:
            # create optim groups. Any parameter that is 2D will be weight decayed, otherwise no.
            # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't
            # NOTE: We're keeping the decay on embeddings, diffusion_policy actually disables decay
            # on embeddings as well.
            decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
            nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
            optim_groups = []
            if decay_params:
                optim_groups.append(
                    {
                        "params": decay_params,
                        "betas": betas,
                        "weight_decay": weight_decay,
                        "lr_schedule": True,  # NOTE: Custom flag to denote that these params should use the gpt lr schedule.
                    }
                )
            if nodecay_params:
                optim_groups.append(
                    {
                        "params": nodecay_params,
                        "betas": betas,
                        "weight_decay": 0.0,
                        "lr_schedule": True,  # NOTE: Custom flag to denote that these params should use the gpt lr schedule.
                    }
                )
        else:
            # NOTE: Here we still override the default weight decay for all parameters.
            optim_groups = [
                {
                    "params": [p for _, p in param_dict.items()],
                    "weight_decay": weight_decay,
                }
            ]
        return optim_groups

    # NOTE: Configuration is split into separate encoder and decoder sections to allow configuring the decay independently.
    # If the encoder is only an mlp, the special gpt config is applied only to the decoder.
    def configured_parameters(self):
        transformer_params = []
        transformer_ignore = []
        if self.mlp_encoder is None:
            encoder_module_names = [
                "in_proj_cond",
                "in_proj_cond_emb",
                "wpe_cond",
                "transformer_encoder",
            ]
            transformer_params.extend(
                self._configured_parameters(
                    encoder_module_names,
                    self.config.use_gpt_init,
                    self.condition_config.weight_decay,
                )
            )
            for name in encoder_module_names:
                transformer_ignore.append(name + ".")
        decoder_module_names = [
            "in_proj",
            "wpe",
            "transformer_decoder",
            "ln_f",
            "lm_head",
        ]
        transformer_params.extend(
            self._configured_parameters(
                decoder_module_names, self.config.use_gpt_init, self.config.weight_decay
            )
        )
        for name in decoder_module_names:
            transformer_ignore.append(name + ".")
        if transformer_params:
            params = transformer_params
            remaining_params = {
                "params": [
                    p
                    for pn, p in self.named_parameters()
                    if not any(pn.startswith(name) for name in transformer_ignore)
                ]
            }
            if remaining_params["params"]:
                params.append(remaining_params)
            # NOTE: Make sure we didn't exclude or duplicate any parameters.
            assert sum(p.numel() for group in params for p in group["params"]) == sum(
                p.numel() for p in self.parameters()
            )
            return params
        return self.parameters()


# Adaptive LayerNorm transformer following DiT policy:
# https://github.com/SudeepDasari/dit-policy


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        # Compute the positional encodings once in log space
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float)
            * -(np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, pos):
        # NOTE: To maintain the same syntax as nn.Embedding we also expect an input range sequence instead of the
        # actual condition, but we're not using the input values here, since they are already pre-calculated. Since
        # out transformer is implemented using the (batch_size, seq_len) order we're not repeating over batch_size
        # here and instead rely on implicit broadcasting for cond+pos_emb.
        """
        Args:
            pos: Tensor of shape (seq_len)

        Returns:
            Tensor of shape (seq_len, d_model) with positional encodings added
        """
        pe = self.pe[: pos.shape[0]]
        return pe.detach().clone()


class TransformerAdaptiveLayerNormEncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation=nn.GELU(),
        layer_norm_eps: float = 1e-5,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            bias=bias,
            batch_first=True,
            **factory_kwargs,
        )
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm1 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.norm2 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = activation

    def forward(self, src, pos, src_mask=None, is_causal: bool = False):
        # NOTE: DiT encoder passes values without positional encodings
        # and applies norm after residual
        # TODO(dit): was this done intentionally due to the non-learnable
        # static cosine position embeddings for condition?
        # src is shape (B, Tc+n, n_embd)
        # pos is shape (Tc+n, n_embd)
        qk = src + pos
        # self-attention block
        src = self.norm1(
            src
            + self.dropout1(
                self.self_attn(
                    qk,
                    qk,
                    src,
                    attn_mask=src_mask,
                    need_weights=False,
                    is_causal=is_causal,
                )[0]
            )
        )
        # feed forward block
        src = self.norm2(
            src
            + self.dropout2(
                self.linear2(self.dropout(self.activation(self.linear1(src))))
            )
        )
        return src

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)


class AdaptiveLayerNorm(nn.Module):
    def __init__(
        self,
        dim,
        zero_init: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        super().__init__()
        self.act = nn.SiLU()
        self.scale = nn.Linear(dim, dim, bias=bias, device=device, dtype=dtype)
        self.shift = (
            None
            if zero_init
            else nn.Linear(dim, dim, bias=bias, device=device, dtype=dtype)
        )

    def forward(self, x, c):
        # x is shape (B, T, n_embd)
        # cond is shape (B, n_embd)
        c = self.act(c)
        if self.shift is None:
            return x * self.scale(c)[:, None]
        return x * self.scale(c)[:, None] + self.shift(c)[:, None]

    def _reset_parameters(self) -> None:
        if self.shift is None:
            self._zero_init()
        else:
            nn.init.xavier_uniform_(self.scale.weight)
            if self.scale.bias is not None:
                nn.init.zeros_(self.scale.bias)
            nn.init.xavier_uniform_(self.shift.weight)
            if self.shift.bias is not None:
                nn.init.zeros_(self.shift.bias)

    def _zero_init(self) -> None:
        nn.init.zeros_(self.scale.weight)
        if self.scale.bias is not None:
            nn.init.zeros_(self.scale.bias)


class TransformerAdaptiveLayerNormDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation=nn.GELU(),
        layer_norm_eps: float = 1e-5,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model,
            nhead,
            dropout=dropout,
            batch_first=True,
            bias=bias,
            **factory_kwargs,
        )
        # Implementation of Feedforward model
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)

        self.norm1 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.norm2 = nn.LayerNorm(
            d_model, eps=layer_norm_eps, bias=bias, **factory_kwargs
        )
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = activation

        # create modulation layers
        self.adaln1 = AdaptiveLayerNorm(
            d_model, zero_init=False, bias=bias, **factory_kwargs
        )
        self.adaln_zero1 = AdaptiveLayerNorm(
            d_model, zero_init=True, bias=bias, **factory_kwargs
        )
        self.adaln2 = AdaptiveLayerNorm(
            d_model, zero_init=False, bias=bias, **factory_kwargs
        )
        self.adaln_zero2 = AdaptiveLayerNorm(
            d_model, zero_init=True, bias=bias, **factory_kwargs
        )

    def forward(self, x, t, cond, x_mask=None, is_causal: bool = False):
        # x is shape (B, T, n_embd)
        # t is shape (B,)
        # cond is shape (B, Tc+n, n_embd)
        # process the conditioning vector first
        cond = torch.mean(cond, axis=1) + t  # shape (B, n_embd)
        # self-attention block
        x2 = self.adaln1(self.norm1(x), cond)
        x2 = self.dropout1(
            self.self_attn(
                x2, x2, x2, attn_mask=x_mask, need_weights=False, is_causal=is_causal
            )[0]
        )
        x = x + self.adaln_zero1(x2, cond)
        # feed forward block
        x2 = self.adaln2(self.norm2(x), cond)
        x2 = self.dropout2(
            self.linear2(self.dropout(self.activation(self.linear1(x2))))
        )
        x = x + self.adaln_zero2(x2, cond)
        return x

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

        for s in (
            self.adaln1,
            self.adaln2,
            self.adaln_zero1,
            self.adaln_zero2,
        ):
            s._reset_parameters()


class AdaptiveLayerNormHead(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dim,
        bias: bool = True,
        device=None,
        dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.adaln_f = nn.Sequential(
            nn.SiLU(), nn.Linear(input_dim, 2 * input_dim, bias=bias, **factory_kwargs)
        )
        # NOTE: The non-learnable layer-norm scaling step (before applying weight and bias)
        # is not actually used in the DiT implementation and the adaptive weight and bias
        # is applied directly to the inputs. We're passing the inputs through the scaling
        # step before applying adaptive weight and bias.
        # self.ln_f = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.ln_f = nn.LayerNorm(
            input_dim, elementwise_affine=False, bias=bias, **factory_kwargs
        )
        self.lm_head = nn.Linear(input_dim, output_dim, bias=bias, **factory_kwargs)

    def forward(self, x, t, cond):
        # x is shape (B, T, n_embd)
        # t is shape (B,)
        # cond is shape (B, Tc+n, n_embd)
        # process the conditioning vector first
        cond = torch.mean(cond, axis=1) + t  # shape (B, n_embd)
        # apply final adaptive layer norm and output projection
        shift, scale = self.adaln_f(cond).chunk(2, dim=-1)
        return self.lm_head(self.ln_f(x) * scale[:, None] + shift[:, None])

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            nn.init.zeros_(p)


class TransformerAdaptiveLayerNormEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [deepcopy(encoder_layer) for _ in range(num_layers)]
        )

        for mod in self.layers:
            mod._reset_parameters()

    def forward(self, src, pos, src_mask=None, is_causal: bool = False):
        output, output_list = src, []
        for mod in self.layers:
            output = mod(output, pos, src_mask=src_mask, is_causal=is_causal)
            output_list.append(output)
        return output_list


class TransformerAdaptiveLayerNormDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [deepcopy(decoder_layer) for _ in range(num_layers)]
        )

        for mod in self.layers:
            mod._reset_parameters()

    def forward(self, x, t, cond_list, x_mask=None, is_causal: bool = False):
        output = x
        for mod, cond in zip(self.layers, cond_list):
            output = mod(output, t, cond, x_mask=x_mask, is_causal=is_causal)
        return output


class DiffusionAdaptiveLayerNormTransformer(nn.Module):
    def __init__(
        self,
        config,
        condition_config,
        condition_input_dim,
        embedded_condition_input_dim,
        input_dim,
        output_dim,
        embedding_dropout=0.0,
    ) -> None:
        super().__init__()
        assert config.block_size is not None
        assert condition_config.block_size is not None
        assert config.n_embd == condition_config.n_embd
        assert config.n_layer == condition_config.n_layer
        assert config.use_gpt_init == condition_config.use_gpt_init

        self.config = config
        # extra mode embedded observation token
        self.n_extra_tokens = 1
        condition_config.block_size += self.n_extra_tokens
        self.condition_config = condition_config

        # action projection and position embeddings
        # NOTE: DiT uses a deeper two-layer mlp sequence with GELU instead of a single projection layer
        self.in_proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.GELU(),
            nn.Linear(input_dim, config.n_embd),
        )
        self.wpe = nn.Embedding(config.block_size, config.n_embd)

        # condition projection and position embeddings
        # NOTE: DiT adds an additional dropout for the observation input processing
        self.in_proj_cond = nn.Sequential(
            nn.Dropout(2 * condition_config.dropout),
            nn.Linear(condition_input_dim, config.n_embd),
        )
        self.in_proj_cond_emb = nn.Sequential(
            nn.Dropout(2 * condition_config.dropout),
            nn.Linear(embedded_condition_input_dim, config.n_embd),
        )
        # NOTE: Specifying a final condition post-proc dropout (as in DiT)
        self.drop_cond = nn.Dropout(condition_config.dropout)
        # NOTE: DiT uses a static non-trainable sine/cosine embedding scheme instead of learnable vectors
        # for the condition. We're using the learnable embeddings, just as GPT.
        # self.wpe_cond = PositionalEncoding(
        #     config.n_embd, max_len=condition_config.block_size
        # )
        self.wpe_cond = nn.Embedding(condition_config.block_size, config.n_embd)

        # diffusion timestep embedding and mlp (as in DiT)
        # NOTE: DiT uses a different mlp sequence for the diffusion time:
        # passing the time embeddings through a smaller intermediary dim (maps to half of embedding dim)
        # first, instead of directly to the embedding dim with extension.
        # And uses SiLU instead of Mish.
        # NOTE: DiT also defines the embedding weight term before sin/cos as a learnable parameter,
        # we 're keeping the weight static.
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(config.n_embd // 2),
            nn.Linear(config.n_embd // 2, config.n_embd),
            nn.SiLU(),
            nn.Linear(config.n_embd, config.n_embd),
        )

        self.transformer_encoder = TransformerAdaptiveLayerNormEncoder(
            encoder_layer=TransformerAdaptiveLayerNormEncoderLayer(
                d_model=config.n_embd,
                nhead=condition_config.n_head,
                dim_feedforward=6 * config.n_embd,  # DiT with adaln-zero uses 6x
                dropout=condition_config.dropout,
                bias=condition_config.bias,
                activation=nn.GELU(),
            ),
            num_layers=config.n_layer,
        )
        self.transformer_decoder = TransformerAdaptiveLayerNormDecoder(
            decoder_layer=TransformerAdaptiveLayerNormDecoderLayer(
                d_model=config.n_embd,
                nhead=config.n_head,
                dim_feedforward=6 * config.n_embd,  # DiT with adaln-zero uses 6x
                dropout=config.dropout,
                bias=config.bias,
                activation=nn.GELU(),
            ),
            num_layers=config.n_layer,
        )

        # NOTE: Creating the regular causal mask manually due to conflicting expectations of mask and is_causal.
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

        # final output action projection
        self.adaln_head = AdaptiveLayerNormHead(
            config.n_embd, output_dim, bias=config.bias
        )

        if config.use_gpt_init:
            # init all weights
            self.apply(self._init_weights)
            # apply special scaled init to the residual projections, per GPT-2 paper
            for pn, p in self.transformer_encoder.named_parameters():
                if pn.endswith("out_proj.weight") or pn.endswith("linear2.weight"):
                    torch.nn.init.normal_(
                        p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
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
            for weight in (
                module.in_proj_weight,
                module.q_proj_weight,
                module.k_proj_weight,
                module.v_proj_weight,
            ):
                if weight is not None:
                    torch.nn.init.normal_(
                        weight,
                        mean=0.0,
                        std=1 / np.sqrt(self.config.n_embd),
                    )
            for bias in (module.in_proj_bias, module.bias_k, module.bias_v):
                if bias is not None:
                    torch.nn.init.zeros_(bias)
        # NOTE: Re-apply the zero init for adaLN output layers (recursion is DFS, so this will be applied after the child linears).
        elif isinstance(module, AdaptiveLayerNorm):
            if module.shift is None:
                module._zero_init()
        elif isinstance(module, AdaptiveLayerNormHead):
            module._reset_parameters()
        # TODO(dit-gpt-init): decide if we should keep all layers of the extended DiT time and projection mlps
        # initialized with the gpt-2 init or only the ones that project to n_embd

    def forward(self, x, t, cond, cond_emb):
        return self.forward_dec(x, t, self.forward_enc(cond, cond_emb))

    def forward_enc(self, cond, cond_emb):
        # cond is shape (B, Tc, obs)
        Bc, Tc, _ = cond.shape
        assert Tc <= (self.condition_config.block_size - self.n_extra_tokens), (
            f"Cannot forward sequence of length {Tc}, block size is only {self.condition_config.block_size - self.n_extra_tokens}"
        )
        # forward projection of condition observations into n_embd
        cond = self.in_proj_cond(cond)  # shape (B, Tc, n_embd)
        # forward projection of mode embedded condition observation into n_embd
        cond_emb = self.in_proj_cond_emb(cond_emb).unsqueeze(1)  # shape (B, 1, n_embd)
        # append the mode embedded observation tokens to condition
        cond = torch.cat([cond, cond_emb], dim=1)  # shape (B, Tc+n, n_embd)
        # forward the final condition post-proc dropout (as in DiT)
        cond = self.drop_cond(cond)

        # forward the condition position embeddings
        pos = torch.arange(
            0, Tc + self.n_extra_tokens, dtype=torch.long, device=cond.device
        )  # shape (Tc+n)
        pos_emb = self.wpe_cond(pos)  # shape (Tc+n, n_embd)
        # forward the blocks of the condition encoder
        # list of len n_layer with shapes (B, Tc+n, n_embd)
        return self.transformer_encoder(cond, pos_emb, src_mask=None, is_causal=False)

    def forward_dec(self, x, t, cond_cache):
        # x is shape (B, T, action)
        B, T, _ = x.shape
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        )
        # cond_cache is a list of len n_layer with shapes (B, Tc+n, n_embd)
        Bc, Tc_n, _ = cond_cache[0].shape
        assert Tc_n <= self.condition_config.block_size, (
            f"Cannot forward sequence of length {Tc_n}, block size is only {self.condition_config.block_size}"
        )
        # t is shape (B,)
        Bt = t.shape[0]
        assert B == Bc == Bt, (
            f"Cannot forward, batch size mismatch, input: {B}, condition: {Bc}, time: {Bt}"
        )
        # forward diffusion time step embedding
        t = self.time_mlp(t)  # shape (B, n_embd)
        # forward projection of input actions into n_embd
        x = self.in_proj(x)  # shape (B, T, n_embd)

        # forward the input position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device)  # shape (T)
        pos_emb = self.wpe(pos)  # shape (T, n_embd)
        x = x + pos_emb  # shape (B, T, n_embd)
        # forward the blocks of the transformer decoder
        # NOTE: We're using causal attention in the decoder, DiT uses non-causal.
        x = self.transformer_decoder(
            x,
            t,
            cond_cache,
            x_mask=self.mask[:, :T],  # this mask will not actually be used by SDPA
            is_causal=True,
        )  # shape (B, T, n_embd)

        # forward the final adaptive layernorm and projection to output (as in DiT)
        return self.adaln_head(x, t, cond_cache[-1])  # shape (B, T, out_dim)

    # gpt-3 parameter weight decay and betas configuration
    def _configured_parameters(
        self, module_names, gpt_init, weight_decay, betas=(0.9, 0.95)
    ):
        # start with all of the candidate parameters (that require grad)
        param_dict = dict()
        for name in module_names:
            param_dict.update(
                {name + "." + pn: p for pn, p in getattr(self, name).named_parameters()}
            )
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        if gpt_init:
            # create optim groups. Any parameter that is 2D will be weight decayed, otherwise no.
            # i.e. all weight tensors in matmuls + embeddings decay, all biases and layernorms don't
            decay_params = [p for _, p in param_dict.items() if p.dim() >= 2]
            nodecay_params = [p for _, p in param_dict.items() if p.dim() < 2]
            optim_groups = []
            if decay_params:
                optim_groups.append(
                    {
                        "params": decay_params,
                        "betas": betas,
                        "weight_decay": weight_decay,
                        "lr_schedule": True,  # NOTE: Custom flag to denote that these params should use the gpt lr schedule.
                    }
                )
            if nodecay_params:
                optim_groups.append(
                    {
                        "params": nodecay_params,
                        "betas": betas,
                        "weight_decay": 0.0,
                        "lr_schedule": True,  # NOTE: Custom flag to denote that these params should use the gpt lr schedule.
                    }
                )
        else:
            # NOTE: Here we still override the default weight decay for all parameters.
            optim_groups = [
                {
                    "params": [p for _, p in param_dict.items()],
                    "weight_decay": weight_decay,
                }
            ]
        return optim_groups

    # NOTE: Configuration is split into separate encoder and decoder sections to allow configuring the decay independently.
    def configured_parameters(self):
        transformer_params = []
        transformer_ignore = []
        encoder_module_names = [
            "in_proj_cond",
            "in_proj_cond_emb",
            "wpe_cond",
            "transformer_encoder",
        ]
        transformer_params.extend(
            self._configured_parameters(
                encoder_module_names,
                self.config.use_gpt_init,
                self.condition_config.weight_decay,
            )
        )
        for name in encoder_module_names:
            transformer_ignore.append(name + ".")
        decoder_module_names = [
            "in_proj",
            "wpe",
            "time_mlp",
            "transformer_decoder",
            "adaln_head",
        ]
        transformer_params.extend(
            self._configured_parameters(
                decoder_module_names, self.config.use_gpt_init, self.config.weight_decay
            )
        )
        for name in decoder_module_names:
            transformer_ignore.append(name + ".")
        if transformer_params:
            params = transformer_params
            remaining_params = {
                "params": [
                    p
                    for pn, p in self.named_parameters()
                    if not any(pn.startswith(name) for name in transformer_ignore)
                ]
            }
            if remaining_params["params"]:
                params.append(remaining_params)
            # NOTE: Make sure we didn't exclude or duplicate any parameters.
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
        adaptive_layer_norm=True,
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
        self.adaptive_layer_norm = adaptive_layer_norm
        self.device = device

        assert self.action_target_horizon <= self.action_horizon
        if not predict_only_future_actions:
            assert self.state_history <= self.action_horizon
            assert self.action_target_horizon <= (
                self.action_horizon - self.state_history + 1
            )

        # init network
        self.net = (
            DiffusionAdaptiveLayerNormTransformer(
                gpt_config,
                gpt_condition_config,
                condition_input_dim=state_dim + num_mode,
                embedded_condition_input_dim=state_dim + embedding_dim + num_mode,
                input_dim=action_dim + num_mode,
                output_dim=action_dim + num_mode,
            )
            if self.adaptive_layer_norm
            else DiffusionCrossAttentionTransformer(
                gpt_config,
                gpt_condition_config,
                condition_input_dim=state_dim + num_mode,
                embedded_condition_input_dim=state_dim + embedding_dim + num_mode,
                input_dim=action_dim + num_mode,
                output_dim=action_dim + num_mode,
                embedding_dropout=embedding_dropout,
                mlp_encoder=mlp_encoder,
            )
        )
        # TODO(transformer-policy): probably not usable with transformer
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

        state_enc_cache = (
            self.net.forward_enc(state_hist, state)
            if self.adaptive_layer_norm
            else None
        )

        for k in self.noise_scheduler.timesteps:
            # predict noise
            timesteps = torch.ones(B, device=self.device) * k

            if add_noise:
                state = self.add_noise(k, state)
                state_hist = self.add_noise(k, state_hist)

            if self.adaptive_layer_norm:
                noise_pred = self.net.forward_dec(
                    noisy_actions, timesteps, state_enc_cache
                )
            else:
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

    def configured_parameters(self):
        params = self.net.configured_parameters()
        if isinstance(params, list):
            # NOTE: Make sure we didn't exclude or duplicate any parameters.
            assert sum(p.numel() for group in params for p in group["params"]) == sum(
                p.numel() for p in self.parameters()
            )
        return params

    def compile(self, **kwargs):
        self.net = torch.compile(self.net, **kwargs)


# NOTE: Chunked MLP decoder ablation
from ddiffpg.models.gpt2 import LatentTemporalTransformer


class ChunkedDiffusionNet(nn.Module):
    def __init__(
        self, transition_dim, cond_dim, dim=256, num_blocks=3, act_fn=nn.Mish()
    ):
        super().__init__()

        self.time_dim = dim
        self.returns_dim = dim

        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, dim * 4),
            act_fn,
            nn.Linear(dim * 4, dim),
        )

        self.transition_dim = transition_dim
        self.action_dim = transition_dim - cond_dim

        embed_dim = dim

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim + transition_dim, 1024),
            act_fn,
            nn.Linear(1024, 512),
            act_fn,
            nn.Linear(512, 256),
            act_fn,
            nn.Linear(256, self.action_dim),
        )

    # Adapt action chunking, following DPPO:
    # https://github.com/irom-princeton/dppo/blob/cc7234ad7ff39a8f32de3af903606723a16f0648/model/diffusion/mlp_diffusion.py#L218
    #  - obs already compressed by outside encoder
    def forward(self, x, time, cond):
        """
        x : [ batch x T x action ]
        time: [ batch x 1 ]
        cond: [ batch x state ]
        returns : [ batch x action ]
        """
        B, Ta, Da = x.shape

        # flatten chunk
        x = x.view(B, -1)

        t = self.time_mlp(time)

        inp = torch.cat([t, cond, x], dim=-1)
        out = self.mlp(inp)

        # unflatten for output
        return out.view(B, Ta, Da)


class ChunkedDiffusionPolicy(nn.Module):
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
        adaptive_layer_norm=True,
        device="cuda",
    ):
        super().__init__()
        if isinstance(state_dim, Sequence):
            state_dim = state_dim[0]
        history_latent: int = 256
        self.state_dim = state_dim + history_latent
        self.embedded_state_dim = state_dim + history_latent + embedding_dim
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
        self.adaptive_layer_norm = adaptive_layer_norm
        self.device = device

        assert self.action_target_horizon <= self.action_horizon
        if not predict_only_future_actions:
            assert self.state_history <= self.action_horizon
            assert self.action_target_horizon <= (
                self.action_horizon - self.state_history + 1
            )

        # init observation history network
        self.history_net = LatentTemporalTransformer(
            gpt_condition_config, state_dim, history_latent
        )

        # init network
        self.net = ChunkedDiffusionNet(
            transition_dim=state_dim
            + embedding_dim
            + (action_dim * self.action_horizon)
            + history_latent
            + num_mode,
            cond_dim=state_dim + embedding_dim + history_latent + num_mode,
        )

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
        state_hist = self.history_net(state_hist)
        state = torch.cat([state, state_hist], dim=-1)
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

            noise_pred = self.net(noisy_actions, timesteps, state)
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
        state_hist = self.history_net(state_hist)
        state = torch.cat([state, state_hist], dim=-1)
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
        noise_pred = self.net(noisy_action, timesteps, state)

        # L2 loss
        loss = nn.functional.mse_loss(noise_pred, noise)
        return loss

    def configured_parameters(self):
        params = self.history_net.configured_parameters()
        params.append(
            {
                "params": [
                    p
                    for pn, p in self.named_parameters()
                    if not pn.startswith("history_net.")
                ]
            }
        )
        # NOTE: Make sure we didn't exclude or duplicate any parameters.
        assert sum(p.numel() for group in params for p in group["params"]) == sum(
            p.numel() for p in self.parameters()
        )
        return params

    def compile(self, **kwargs):
        self.net = torch.compile(self.net, **kwargs)
        self.history_net = torch.compile(self.history_net, **kwargs)

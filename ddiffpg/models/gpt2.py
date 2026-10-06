import torch
import math
import torch.nn as nn
import numpy as np
from torch.nn import functional as F
from dataclasses import dataclass


@dataclass
class GPTConfig:
    block_size: int = 10  # max sequence length
    n_layer: int = 2  # number of layers
    n_head: int = 2  # number of heads
    n_embd: int = 128  # embedding dimension
    dropout: float = 0.0
    bias: bool = False  # True: bias in Linears and LayerNorms, like GPT-2. False: a bit better and faster
    weight_decay: float = 0.1
    # Unified flag to denote if all specialized GPT initialization steps should be used.
    #   - create weight decay and nodecay optim groups
    #   - apply scaled weight initialization
    #   - use lr schedule with warmup and cosine decay
    #   - use gpt-tuned optimizer betas
    use_gpt_init: bool = True


# Manual implementations following:
# https://github.com/karpathy/ng-video-lecture
# https://github.com/karpathy/nanoGPT


# NOTE: This is no longer necessary from torch==2.1.0, which implemented the bias argument.
class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        # regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.dropout = config.dropout
        # flash attention make GPU go brrrr but support is only in PyTorch >= 2.0
        self.flash = hasattr(torch.nn.functional, "scaled_dot_product_attention")
        if not self.flash:
            print(
                f"{__class__} -> WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0"
            )

    def forward(self, x):
        # batch size, sequence length, embedding dimensionality (n_embd)
        B, T, C = x.size()
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # nh is "number of heads", hs is "head size", and C (number of channels) = nh * hs
        # e.g. in GPT-2 (124M), n_head=12, hs=64, so nh*hs=C=768 channels in the Transformer
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        # shapes (B, nh, T, hs)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # non-causal self-attention; self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        # TODO(history-init-mask): decide if it makes sense to use some custom mask here to mask out
        # the unused history elements if the input history is smaller that total history size (e.g. at rollout start)
        #   - explicitly initialize the full history with the same initial observation
        #   - always mask out the yet unused history items here
        #   - just initialize the unused history items to some default (zero) values and forward without masking
        #   - use the torch.nested tensors, which should be applicable exactly for this kind of usage
        if self.flash:
            # efficient attention using Flash Attention CUDA kernels
            y = torch.nn.functional.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0,
                is_causal=False,
            )
        else:
            # manual implementation of attention
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v  # (B, nh, T, T) x (B, nh, T, hs) -> (B, nh, T, hs)

        # re-assemble all head outputs side by side
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y


class MLP(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


class Block(nn.Module):
    def __init__(self, config) -> None:
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, bias=config.bias)
        self.attn = MultiHeadSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, bias=config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        # NOTE: Cannot use in-place addition here!
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class ManualLatentTemporalTransformer(nn.Module):
    def __init__(self, config, input_size, output_size) -> None:
        super().__init__()
        assert config.block_size is not None
        self.config = config

        self.in_proj = nn.Linear(input_size, config.n_embd)
        self.latent_token = nn.Parameter(torch.zeros(1, 1, config.n_embd))
        self.transformer_encoder = nn.ModuleDict(
            dict(
                wpe=nn.Embedding(config.block_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, output_size, bias=False)

        if config.use_gpt_init:
            # init all weights
            self.apply(self._init_weights)
            # apply special scaled init to the residual projections, per GPT-2 paper
            for pn, p in self.named_parameters():
                if pn.endswith("c_proj.weight"):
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

    def forward(self, x):
        # x is shape (B, T, obs)
        B, T, _ = x.shape
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        )
        # forward projection of input observations into n_embd (similar to ViT)
        x = self.in_proj(x)  # shape (B, T, n_embd)
        # forward the position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device)  # shape (T)
        pos_emb = self.transformer_encoder.wpe(pos)  # shape (T, n_embd)
        x += pos_emb  # shape(B, T, n_embd)
        # expand the latent token to full batch and prepend
        batch_latent_token = self.latent_token.expand(B, -1, -1)
        x = torch.cat([batch_latent_token, x], dim=1)  # shape (B, T+1, n_embd)
        # forward the blocks of the transformer
        for block in self.transformer_encoder.h:
            x = block(x)
        # forward the final layernorm
        x = self.transformer_encoder.ln_f(x)  # shape (B, T+1, n_embd)
        # extract only the prepended extra token (as in ViT)
        x = x[:, 0]  # shape (B, n_embd)
        # forward the final projection to latent output (similar to ViT, ours is not a prediction head, but a latent vector)
        return self.lm_head(x)  # shape (B, out_size)

    # gpt-3 parameter weight decay and betas configuration
    def configured_parameters(self, betas=(0.9, 0.95)):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        if self.config.use_gpt_init:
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
                        "weight_decay": self.config.weight_decay,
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
            num_decay_params = sum(p.numel() for p in decay_params)
            num_nodecay_params = sum(p.numel() for p in nodecay_params)
            print(
                f"{__class__} -> num decayed parameter tensors: {len(decay_params)} with {num_decay_params:,} parameters".replace(
                    ",", " "
                )
            )
            print(
                f"{__class__} -> num non-decayed parameter tensors: {len(nodecay_params)} with {num_nodecay_params:,} parameters".replace(
                    ",", " "
                )
            )
        else:
            # NOTE: Here we still override the default weight decay for all parameters.
            optim_groups = [
                {
                    "params": [p for _, p in param_dict.items()],
                    "weight_decay": self.config.weight_decay,
                },
            ]
        # NOTE: Make sure we didn't exclude or duplicate any parameters.
        assert sum(p.numel() for group in optim_groups for p in group["params"]) == sum(
            p.numel() for p in self.parameters()
        )
        return optim_groups


# Native implementation using the torch nn modules.


class LatentTemporalTransformer(nn.Module):
    def __init__(self, config, input_size, output_size) -> None:
        super().__init__()
        assert config.block_size is not None
        self.config = config

        self.in_proj = nn.Linear(input_size, config.n_embd)
        self.latent_token = nn.Parameter(torch.zeros(1, 1, config.n_embd))
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=nn.TransformerEncoderLayer(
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
            enable_nested_tensor=False,
        )
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, output_size, bias=False)

        if config.use_gpt_init:
            # init all weights
            self.apply(self._init_weights)
            # apply special scaled init to the residual projections, per GPT-2 paper
            for pn, p in self.named_parameters():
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

    def forward(self, x):
        # x is shape (B, T, obs)
        B, T, _ = x.shape
        assert T <= self.config.block_size, (
            f"Cannot forward sequence of length {T}, block size is only {self.config.block_size}"
        )
        # forward projection of input observations into n_embd (similar to ViT)
        x = self.in_proj(x)  # shape (B, T, n_embd)
        # forward the position embeddings
        pos = torch.arange(0, T, dtype=torch.long, device=x.device)  # shape (T)
        pos_emb = self.wpe(pos)  # shape (T, n_embd)
        x += pos_emb  # shape(B, T, n_embd)
        # expand the latent token to full batch and prepend
        batch_latent_token = self.latent_token.expand(B, -1, -1)
        x = torch.cat([batch_latent_token, x], dim=1)  # shape (B, T+1, n_embd)
        # forward the blocks of the transformer
        x = self.transformer_encoder(x, mask=None, is_causal=False)
        # forward the final layernorm
        x = self.ln_f(x)  # shape (B, T+1, n_embd)
        # extract only the prepended extra token (as in ViT)
        x = x[:, 0]  # shape (B, n_embd)
        # forward the final projection to latent output (similar to ViT, ours is not a prediction head, but a latent vector)
        return self.lm_head(x)  # shape (B, out_size)

    # gpt-3 parameter weight decay and betas configuration
    def configured_parameters(self, betas=(0.9, 0.95)):
        # start with all of the candidate parameters (that require grad)
        param_dict = {pn: p for pn, p in self.named_parameters()}
        # filter out those that do not require grad
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        if self.config.use_gpt_init:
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
                        "weight_decay": self.config.weight_decay,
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
                    "weight_decay": self.config.weight_decay,
                },
            ]
        # NOTE: Make sure we didn't exclude or duplicate any parameters.
        assert sum(p.numel() for group in optim_groups for p in group["params"]) == sum(
            p.numel() for p in self.parameters()
        )
        return optim_groups


# LSTM wrapper for ablations.


class LSTM(nn.LSTM):
    def __init__(self, config, input_size, output_size, **kwargs) -> None:
        super().__init__(
            config.n_embd,
            config.n_embd,
            batch_first=True,
            num_layers=config.n_layer,
            bias=config.bias,
            dropout=config.dropout,
            **kwargs,
        )

        self.in_proj = nn.Linear(input_size, config.n_embd)
        self.latent_token = nn.Parameter(torch.zeros(1, 1, config.n_embd))
        self.lm_head = nn.Linear(config.n_embd, output_size, bias=False)

    def forward(self, input, hx=None):
        B, _, _ = input.shape
        input = self.in_proj(input)  # shape (B, T, n_embd)
        batch_latent_token = self.latent_token.expand(B, -1, -1)
        input = torch.cat([batch_latent_token, input], dim=1)  # shape (B, T+1, n_embd)
        input = super().forward(input, hx)[0]
        input = input[:, 0]  # shape (B, n_embd)
        return self.lm_head(input)

    def configured_parameters(self, _=None):
        return [{"params": [p for p in self.parameters()]}]

import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from ddiffpg.models.mlp import MLPNet


class Embedder(MLPNet):
    def __init__(
        self,
        state_dim,
        embedding_dim,
        hidden_layers=None,
        fused_adam_w=False,
        use_amp=False,
        device=torch.device("cuda"),
    ):
        super().__init__(
            in_dim=state_dim, out_dim=embedding_dim, hidden_layers=hidden_layers
        )
        self.device = device
        self.use_amp = use_amp
        self.optimizer = torch.optim.AdamW(
            self.net.parameters(), 1e-4, fused=fused_adam_w
        )

    def forward(self, x):
        return super().forward(x)

    def update(self, state, embedding):
        with torch.autocast(
            device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp
        ):
            predict_embedding = self.net(state)
            loss = F.mse_loss(predict_embedding, embedding.detach())
        grad_norm = self.optimizer_update(self.optimizer, loss)
        return loss.item(), grad_norm.item()

    def optimizer_update(self, optimizer, objective):
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        grad_norm = clip_grad_norm_(
            parameters=(p for g in optimizer.param_groups for p in g["params"]),
            max_norm=1.0,
        )
        optimizer.step()
        return grad_norm

    def compile(self, **kwargs):
        self.net = torch.compile(self.net, **kwargs)

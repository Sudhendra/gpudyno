"""Same Llama-3 8B Transformer Block using UNFUSED eager RMSNorm (to test fusion detection & `gpudyno diff`)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

BATCH = 4
SEQ = 512
HIDDEN = 4096
INTER = 14336
N_Q_HEADS = 32
N_KV_HEADS = 8
HEAD_DIM = 128


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1_w = nn.Parameter(torch.ones(HIDDEN))
        self.norm2_w = nn.Parameter(torch.ones(HIDDEN))
        self.qkv = nn.Linear(HIDDEN, (N_Q_HEADS + 2 * N_KV_HEADS) * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(N_Q_HEADS * HEAD_DIM, HIDDEN, bias=False)
        self.gate_up = nn.Linear(HIDDEN, 2 * INTER, bias=False)
        self.down = nn.Linear(INTER, HIDDEN, bias=False)

    def _eager_rmsnorm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self._eager_rmsnorm(x, self.norm1_w)
        qkv = self.qkv(h)
        q_dim = N_Q_HEADS * HEAD_DIM
        kv_dim = N_KV_HEADS * HEAD_DIM
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(b, s, N_Q_HEADS, HEAD_DIM).transpose(1, 2)
        k = k.view(b, s, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(b, s, N_KV_HEADS, HEAD_DIM).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, q_dim)
        x = x + self.o_proj(attn)
        h2 = self._eager_rmsnorm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


def get_inputs():
    return [torch.randn(BATCH, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda")]

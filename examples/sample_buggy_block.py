"""Intentional shape-mismatch bug (forgets SwiGLU chunk) — caught on CPU in <50ms by `gpudyno dryrun`."""

import torch
import torch.nn as nn
import torch.nn.functional as F

BATCH = 4
SEQ = 512
HIDDEN = 4096
INTER = 14336


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.RMSNorm(HIDDEN)
        self.gate_up = nn.Linear(HIDDEN, 2 * INTER, bias=False)
        self.down = nn.Linear(INTER, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        # Bug: gate_up outputs 2*INTER (28672), but down expects INTER (14336)!
        return x + self.down(self.gate_up(h))


def get_inputs():
    return [torch.randn(BATCH, SEQ, HIDDEN, dtype=torch.bfloat16, device="cuda")]

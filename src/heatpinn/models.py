"""MLP u_theta(x, t): 2 -> 32 -> 32 -> 32 -> 1, Tanh. 2241 parameters by default."""
import copy

import numpy as np
import torch
from torch import nn

_ACT = {"tanh": nn.Tanh, "silu": nn.SiLU, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, hidden_layers=3, width=32, activation="tanh", fourier_features=False, fourier_n=3, L=1.0,
                 init="xavier"):
        super().__init__()
        self.fourier_n = int(fourier_n) if fourier_features else 0
        self.L = float(L)
        dims = [2 + 2 * self.fourier_n] + [width] * hidden_layers + [1]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(_ACT[activation]())
        self.net = nn.Sequential(*layers)
        # init: "xavier" = Xavier-uniform (gain 1) weights, zero biases; "pytorch_default" = nn.Linear default
        if init == "xavier":
            for m in self.net:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight, gain=1.0)
                    nn.init.zeros_(m.bias)
        elif init != "pytorch_default":
            raise ValueError(f"model.init must be 'xavier' or 'pytorch_default', got '{init}'")

    def forward(self, x, t):
        """x, t: tensors of the same shape; returns u of that shape."""
        feats = [x, t]
        for k in range(1, self.fourier_n + 1):                      # optional spatial Fourier features
            feats += [torch.sin(k * np.pi * x / self.L), torch.cos(k * np.pi * x / self.L)]
        return self.net(torch.stack(feats, dim=-1)).squeeze(-1)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def make_model(cfg, seed):
    """Create the network right after torch.manual_seed(seed): same seed -> same initial weights."""
    torch.manual_seed(int(seed))
    m = cfg["model"]
    net = MLP(m["hidden_layers"], m["width"], m["activation"], m["fourier_features"], m["fourier_n"], cfg["problem"]["L"], m["init"])
    dtype = torch.float64 if cfg["train"]["dtype"] == "float64" else torch.float32
    return net.to(dtype)


def clone_model(model):
    """deepcopy: MLP and PINN start from identical weights."""
    return copy.deepcopy(model)

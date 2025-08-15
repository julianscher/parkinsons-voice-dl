import argparse
from typing import List

from torch import nn
from src.model.builder import Builder


class MLP(nn.Module):

    def __init__(self, in_dim: int, hidden_dims: List[int], out_dim: int, param_init: str, activation: str,
                 args: argparse.Namespace):
        super(MLP, self).__init__()
        self.in_dim = in_dim
        self.hidden_dims = hidden_dims
        self.out_dim = out_dim
        self.param_init = param_init
        self.activation = activation

        self.net = nn.Sequential()
        builder = Builder()

        dims = [in_dim] + hidden_dims + [out_dim]

        for l in range(len(dims) - 1):
            self.net.append(builder.linear(dims[l], dims[l + 1], bias=True, param_init=param_init))
            if l < len(dims) - 2:
                self.net.append(builder.activation_fn(activation))

        print("-" * 100)
        print(self)
        print("-" * 100)

    def forward(self, x):
        out = self.net(x)
        return out

from torch import nn


class Builder(object):
    def __init__(self):
        pass

    def linear(self, in_features, out_features, bias, param_init):
        lin = nn.Linear(in_features, out_features, bias=bias)
        self._init_linear(lin, param_init)
        return lin

    def conv(self):
        pass

    def _init_linear(self, lin, param_init):
        if param_init == "default":
            pass

        elif param_init == "uniform":
            nn.init.uniform_(lin.weight, -2.5, 2.5)
            nn.init.uniform_(lin.bias, -2.5, 2.5)

        elif param_init == "normal":
            nn.init.normal_(lin.weight, std=1.5)
            nn.init.normal_(lin.bias, std=1.5)

        elif param_init == "zeros":
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def activation_fn(self, activation):
        if activation == "relu":
            return nn.ReLU(inplace=True)
        elif activation == "sigmoid":
            return nn.Sigmoid()
        elif activation == "tanh":
            return nn.Tanh()
        elif activation == "gelu":
            return nn.GELU()




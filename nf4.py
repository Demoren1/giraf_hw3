import torch
from torch import nn
from torch.nn import functional as F


LEVELS = torch.tensor(
    [
        -1.0,
        -0.69619280,
        -0.52507305,
        -0.39491749,
        -0.28444138,
        -0.18477343,
        -0.09105004,
        0.0,
        0.07958030,
        0.16093020,
        0.24611230,
        0.33791524,
        0.44070983,
        0.56261700,
        0.72295684,
        1.0,
    ]
)


class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        ctx.dtype = x.dtype
        return F.linear(x, layer.unpack().to(x.dtype))

    @staticmethod
    def backward(ctx, grad):
        weight = ctx.layer.unpack().to(grad.dtype)
        return (grad @ weight).to(ctx.dtype), None


class NF4Linear(nn.Module):
    def __init__(self, base):
        super().__init__()
        if base.bias is not None or base.weight.requires_grad:
            raise ValueError("Ожидалась замороженная матрица без смещения")
        self.in_features = base.in_features
        self.out_features = base.out_features
        blocks = base.weight.cpu().float().reshape(-1, 64)
        scales = blocks.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        boundaries = (LEVELS[1:] + LEVELS[:-1]) / 2
        codes = torch.bucketize(blocks / scales, boundaries).to(torch.uint8)
        packed = codes[:, ::2] * 16 + codes[:, 1::2]
        table = torch.cartesian_prod(LEVELS, LEVELS)
        self.register_buffer("packed", packed)
        self.register_buffer("scales", scales.to(base.weight.dtype))
        self.register_buffer("table", table.to(base.weight.dtype))

    def unpack(self):
        blocks = self.table[self.packed.int()].reshape(-1, 64)
        return (blocks * self.scales).reshape(self.out_features, self.in_features)

    def forward(self, x):
        return FrozenLinear.apply(x, self)


def quantize(model):
    layers = [module for module in model.modules() if hasattr(module, "lora_A")]
    for layer in layers:
        base = layer.base_layer
        layer.base_layer = NF4Linear(base).to(base.weight.device)
    return len(layers)

import torch
import torch.nn as nn


def default_init_weights(*args, **kwargs):
    return None


def make_layer(basic_block, num_basic_block, **kwarg):
    layers = []
    for _ in range(num_basic_block):
        layers.append(basic_block(**kwarg))
    return nn.Sequential(*layers)


def pixel_unshuffle(x, scale):
    b, c, hh, hw = x.size()
    out_h, out_w = hh // scale, hw // scale
    x = x.view(b, c, out_h, scale, out_w, scale)
    return x.permute(0, 1, 3, 5, 2, 4).reshape(b, c * scale * scale, out_h, out_w)

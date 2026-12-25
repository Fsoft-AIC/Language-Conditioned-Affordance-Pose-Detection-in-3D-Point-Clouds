import torch.nn as nn


def weights_init(m):
    """Initialize the 2D convolutions of PointNet++."""
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)

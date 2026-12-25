import math

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pointnet_util import (
    PointNetFeaturePropagation,
    PointNetSetAbstractionAll,
    PointNetSetAbstractionMsg,
    farthest_point_sample,
    index_points,
)


class TextEncoder(nn.Module):
    """Encode texts with CLIP.

    The CLIP model is frozen, so the features of each text are computed only once.
    The model is loaded at the first use, after the GPU has been selected.
    """
    def __init__(self, device):
        super().__init__()
        self.device = device
        self.clip_model = None
        self.cache = {}

    def load(self):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):  # keep the random state of the training
            self.clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k",
                                                                          device=self.device)
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")

    @torch.no_grad()
    def forward(self, texts):
        """Return the features of a string or a list of strings, size [number of texts, 512]."""
        texts = [texts] if isinstance(texts, str) else texts
        new_texts = sorted(set(texts) - set(self.cache))
        if new_texts:
            if self.clip_model is None:
                self.load()
            self.cache.update(zip(new_texts, self.clip_model.encode_text(self.tokenizer(new_texts).to(self.device))))
        return torch.stack([self.cache[text] for text in texts])


class PointNetPlusPlus(nn.Module):
    """PointNet++ backbone. The radii (in meters) are chosen for objects of 10-50 cm."""
    def __init__(self):
        super().__init__()
        self.sa1 = PointNetSetAbstractionMsg(npoint=512, radius_list=[0.0125, 0.025, 0.05], nsample_list=[32, 64, 128],
                                             in_channel=3, mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(npoint=128, radius_list=[0.05, 0.1], nsample_list=[64, 128],
                                             in_channel=320, mlp_list=[[128, 128, 256], [128, 196, 256]])
        self.sa3 = PointNetSetAbstractionAll(in_channel=512 + 3, mlp=[256, 512, 1024])

        self.fp3 = PointNetFeaturePropagation(in_channel=1536, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=576, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=134, mlp=[128, 128])

        self.conv1 = nn.Conv1d(128, 512, 1)
        self.bn1 = nn.BatchNorm1d(512)

    def forward(self, xyz, fps_idx=None):
        """
        Args:
            xyz: point clouds, size [B, N, 3]
            fps_idx: indices of the farthest point sampling in sa1 and sa2, computed here if not given

        Returns:
            point-wise features, size [B, 512, N]
            point cloud representations, size [B, 1024]
        """
        fps_idx1, fps_idx2 = (None, None) if fps_idx is None else fps_idx
        # Set abstraction layers. The positions are also the input features.
        xyz = xyz.transpose(1, 2)
        l1_xyz, l1_points = self.sa1(xyz, xyz, fps_idx1)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points, fps_idx2)
        l3_points = self.sa3(l2_xyz, l2_points)

        # Feature propagation layers
        l2_points = self.fp3(l2_xyz, None, l2_points, l3_points)
        l1_points = self.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
        l0_points = self.fp1(xyz, l1_xyz, torch.cat([xyz, xyz], dim=1), l1_points)
        return self.bn1(self.conv1(l0_points)), l3_points.squeeze(-1)


@torch.no_grad()
def precompute_fps(xyz, num_variants, npoints=(512, 128)):
    """Precompute the farthest point sampling of PointNetPlusPlus for several random starting points.

    Args:
        xyz: point clouds, size [S, N, 3]
        num_variants: number of samplings per point cloud
        npoints: number of points sampled in sa1 and sa2

    Returns:
        indices for sa1 and sa2, sizes [S, num_variants, 512] and [S, num_variants, 128]
    """
    idx1 = [farthest_point_sample(xyz, npoints[0]) for _ in range(num_variants)]
    idx2 = [farthest_point_sample(index_points(xyz, idx), npoints[1]) for idx in idx1]
    return torch.stack(idx1, dim=1).cpu(), torch.stack(idx2, dim=1).cpu()


class PoseNet(nn.Module):
    """Residual MLP that predicts the noise in a denoising step of the diffusion."""
    def __init__(self, pose_dim=9, width=512, num_blocks=4, time_dim=128):
        super().__init__()
        self.cloud_net = nn.Sequential(nn.Linear(1024, 256), nn.GELU())
        self.text_net = nn.Sequential(nn.Linear(512, 256), nn.GELU())
        self.input_layer = nn.Linear(pose_dim + time_dim + 512, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            for _ in range(num_blocks)
        ])
        self.output_layer = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, pose_dim))
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(time_dim // 2) / (time_dim // 2 - 1)),
                             persistent=False)

    def forward(self, g, c, t, context_mask, _t):
        """
        Args:
            g: noisy pose vectors, size [B, 9]
            c: point cloud representations, size [B, 1024]
            t: affordance texts, size [B, 512]
            context_mask: masks {0, 1} for the contexts, size [B, 1]
            _t: timesteps in (0, 1], size [B]
        """
        angles = 1000 * _t[:, None] * self.frequencies
        c = self.cloud_net(c * context_mask)
        t = self.text_net(F.normalize(t, dim=1) * context_mask)
        h = self.input_layer(torch.cat((g, angles.sin(), angles.cos(), c, t), dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.output_layer(h)

import math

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


class TextEncoder:
    """Encode texts with a frozen text encoder: 'clip' (CLIP ViT-B/32) or 'mpnet' (the sentence encoder all-mpnet-base-v2).

    The features of each text are computed only once. The encoder is loaded at the first use, after the GPU
    has been selected, and it is not part of the checkpoints.
    """
    DIMS = {'clip': 512, 'mpnet': 768}

    def __init__(self, name='clip'):
        if name not in self.DIMS:
            raise ValueError(f"Unknown text encoder {name}, choose one of {list(self.DIMS)}!")
        self.name = name
        self.dim = self.DIMS[name]
        self.encode = None
        self.cache = {}

    def load(self):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):  # keep the random state of the training
            if self.name == 'clip':
                import open_clip
                model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k", device='cuda')
                tokenizer = open_clip.get_tokenizer("ViT-B-32")
                self.encode = lambda texts: model.encode_text(tokenizer(texts).cuda())
            else:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device='cuda')
                self.encode = lambda texts: model.encode(texts, convert_to_tensor=True, show_progress_bar=False)

    @torch.no_grad()
    def __call__(self, texts):
        """Return the features of a string or a list of strings, size [number of texts, dim]."""
        texts = [texts] if isinstance(texts, str) else texts
        new_texts = sorted(set(texts) - set(self.cache))
        if new_texts:
            if self.encode is None:
                self.load()
            self.cache.update(zip(new_texts, self.encode(new_texts).clone()))
        return torch.stack([self.cache[text] for text in texts])


class PointNetPlusPlus(nn.Module):
    """PointNet++ backbone. The radii (in meters) are chosen for objects of 10-50 cm."""
    def __init__(self, out_dim):
        super().__init__()
        self.sa1 = PointNetSetAbstractionMsg(npoint=512, radius_list=[0.0125, 0.025, 0.05], nsample_list=[32, 64, 128],
                                             in_channel=3, mlp_list=[[32, 32, 64], [64, 64, 128], [64, 96, 128]])
        self.sa2 = PointNetSetAbstractionMsg(npoint=128, radius_list=[0.05, 0.1], nsample_list=[64, 128],
                                             in_channel=320, mlp_list=[[128, 128, 256], [128, 196, 256]])
        self.sa3 = PointNetSetAbstractionAll(in_channel=512 + 3, mlp=[256, 512, 1024])

        self.fp3 = PointNetFeaturePropagation(in_channel=1536, mlp=[256, 256])
        self.fp2 = PointNetFeaturePropagation(in_channel=576, mlp=[256, 128])
        self.fp1 = PointNetFeaturePropagation(in_channel=134, mlp=[128, 128])

        self.conv1 = nn.Conv1d(128, out_dim, 1)
        self.bn1 = nn.BatchNorm1d(out_dim)

    def forward(self, xyz, fps_idx=None):
        """
        Args:
            xyz: point clouds, size [B, N, 3]
            fps_idx: indices of the farthest point sampling in sa1 and sa2, computed here if not given

        Returns:
            point-wise features, size [B, out_dim, N]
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


def mlp(in_dim, hidden_dim, out_dim, norm=False):
    layers = [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, out_dim)]
    return nn.Sequential(nn.LayerNorm(in_dim), *layers) if norm else nn.Sequential(*layers)


class ContextNet(nn.Module):
    """Combine the point cloud and the text into a unified context, weighted by their influence masks."""
    def __init__(self, dim, pose_dim, feature_dim):
        super().__init__()
        self.cloud_layer = nn.Linear(feature_dim, dim)
        self.text_layer = nn.Linear(feature_dim, dim)
        self.cloud_influence_net = mlp(2 * dim + pose_dim, dim, dim)
        self.text_influence_net = mlp(2 * dim + pose_dim, dim, dim)

    def forward(self, g, c, t, time):
        c, t = self.cloud_layer(c), self.text_layer(t)
        influences = torch.stack((self.cloud_influence_net(torch.cat((c, g, time), dim=1)),
                                  self.text_influence_net(torch.cat((t, g, time), dim=1)))).softmax(dim=0)
        return c * influences[0] + t * influences[1]


class PoseNet(nn.Module):
    """U-Net that predicts the noise in a denoising step of the diffusion, with one ContextNet per upscaling MLP."""
    def __init__(self, text_dim, pose_dim=9, dims=(512, 256, 128), feature_dim=512, time_dim=128):
        super().__init__()
        dim1, dim2, dim3 = dims
        self.cloud_net = nn.Sequential(nn.Linear(1024, feature_dim), nn.LayerNorm(feature_dim), nn.GELU())
        self.text_net = nn.Sequential(nn.Linear(text_dim, feature_dim), nn.LayerNorm(feature_dim), nn.GELU())
        self.down1 = mlp(pose_dim, dim1, dim1)
        self.down2 = mlp(dim1, dim2, dim2, norm=True)
        self.down3 = mlp(dim2, dim3, dim3, norm=True)
        self.time_nets = nn.ModuleList([mlp(time_dim, dim, dim) for dim in (dim3, dim2, dim1)])
        self.context_nets = nn.ModuleList([ContextNet(dim, pose_dim, feature_dim) for dim in (dim3, dim2, dim1)])
        self.up_nets = nn.ModuleList([
            mlp(dim3 + dim2, dim2, dim2, norm=True),
            mlp(dim2 + dim1, dim1, dim1, norm=True),
            mlp(dim1 + pose_dim, dim1, pose_dim, norm=True),
        ])
        self.text_scale = math.sqrt(text_dim)
        self.register_buffer('frequencies', torch.exp(-math.log(10000) * torch.arange(time_dim // 2) / (time_dim // 2 - 1)),
                             persistent=False)

    def forward(self, g, c, t, context_mask, _t):
        """
        Args:
            g: noisy pose vectors, size [B, 9]
            c: point cloud representations, size [B, 1024]
            t: affordance texts, size [B, text_dim]
            context_mask: masks {0, 1} for the contexts, size [B, 1]
            _t: timesteps in (0, 1], size [B]
        """
        angles = 1000 * _t[:, None] * self.frequencies
        time_embedding = torch.cat((angles.sin(), angles.cos()), dim=1)
        c = self.cloud_net(c * context_mask)
        t = self.text_net(F.normalize(t, dim=1) * self.text_scale * context_mask)

        down1 = self.down1(g)
        down2 = self.down2(down1)
        h = self.down3(down2)
        for time_net, context_net, up_net, skip in zip(self.time_nets, self.context_nets, self.up_nets, (down2, down1, g)):
            time = time_net(time_embedding)
            context = context_net(g, c, t, time)
            h = up_net(torch.cat((h * context + time, skip), dim=1))
        return h

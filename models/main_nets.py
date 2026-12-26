import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R

from .components import PointNetPlusPlus, PoseNet, TextEncoder
from .weights_init import weights_init


def linear_diffusion_schedule(betas, T):
    """Coefficients of the diffusion with a linear noise schedule."""
    beta_t = (betas[1] - betas[0]) * torch.arange(0, T + 1, dtype=torch.float32) / T + betas[0]
    sqrt_beta_t = torch.sqrt(beta_t)
    alpha_t = 1 - beta_t
    log_alpha_t = torch.log(alpha_t)
    alphabar_t = torch.cumsum(log_alpha_t, dim=0).exp()

    sqrtab = torch.sqrt(alphabar_t)
    oneover_sqrta = 1 / torch.sqrt(alpha_t)

    sqrtmab = torch.sqrt(1 - alphabar_t)
    mab_over_sqrtmab_inv = (1 - alpha_t) / sqrtmab

    return {
        "alpha_t": alpha_t,  # \alpha_t
        "oneover_sqrta": oneover_sqrta,  # 1/\sqrt{\alpha_t}
        "sqrt_beta_t": sqrt_beta_t,  # \sqrt{\beta_t}
        "alphabar_t": alphabar_t,  # \bar{\alpha_t}
        "sqrtab": sqrtab,  # \sqrt{\bar{\alpha_t}}
        "sqrtmab": sqrtmab,  # \sqrt{1-\bar{\alpha_t}}
        "mab_over_sqrtmab": mab_over_sqrtmab_inv,  # (1-\alpha_t)/\sqrt{1-\bar{\alpha_t}}
    }


class DetectionDiffusion(nn.Module):
    """Detect the affordance region of an object, and generate gripper poses for the affordance with a diffusion model.

        - Point clouds are centered, but not rescaled, because the size of the gripper is fixed.
        - The diffusion works on vectors of size 9: the first two columns of the rotation matrix and the scaled translation.
        - A training batch consists of objects, each with all its affordances and poses.

    Inputs and outputs are in the original coordinate frame of the object.
    """
    def __init__(self, text_encoder='clip', betas=(1e-4, 0.02), n_T=1000, background_text='none', drop_prob=0.1,
                 translation_scale=0.1):
        """
        Args:
            text_encoder: 'clip' or 'mpnet'
            betas: first and last noise level of the diffusion
            n_T: number of diffusion steps
            background_text: text for the points outside of the affordance region
            drop_prob: probability to drop the conditions
            translation_scale: typical distance (m) of the grippers to the object center, which is mapped to 1
        """
        super().__init__()
        self.text_encoder = TextEncoder(text_encoder)
        self.pointnetplusplus = PointNetPlusPlus(self.text_encoder.dim)     # point and text features have the same size
        self.pointnetplusplus.apply(weights_init)
        self.posenet = PoseNet(self.text_encoder.dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        # Available as attributes, e.g. self.sqrtab
        for k, v in linear_diffusion_schedule(betas, n_T).items():
            self.register_buffer(k, v)

        self.n_T = n_T
        self.background_text = background_text
        self.drop_prob = drop_prob
        self.translation_scale = translation_scale

    def encode(self, xyz, fps_idx=None):
        """Return the point-wise features, the point cloud representations and the centers of the objects."""
        center = xyz.mean(dim=1)    # size [B, 3]
        point_features, c = self.pointnetplusplus(xyz - center[:, None], fps_idx)
        return point_features, c, center

    def affordance_log_prob(self, point_features, foreground_text_features):
        """Return the log-probabilities of [background, affordance] for each point, size [P, 2, 2048]."""
        background_text_features = self.text_encoder([self.background_text]).expand_as(foreground_text_features)
        text_features = torch.stack((background_text_features, foreground_text_features), dim=1)    # size [P, 2, D]
        logits = self.logit_scale * F.normalize(text_features, dim=2) @ F.normalize(point_features, dim=1)
        return F.log_softmax(logits, dim=1)

    def forward(self, xyz, object_index, text, affordance_label, poses, fps_idx=None):
        """Compute the losses for B objects with P object-affordance pairs and N poses per pair.

        Args:
            xyz: point clouds, size [B, 2048, 3]
            object_index: the object of each pair, size [P]
            text: the affordance of each pair, P strings
            affordance_label: size [P, 2048]
            poses: homogeneous transformations, size [P, N, 4, 4]
        """
        point_features, c, center = self.encode(xyz, fps_idx)
        text_features = self.text_encoder(text)
        affordance_loss = F.nll_loss(self.affordance_log_prob(point_features[object_index], text_features), affordance_label)

        translation = (poses[..., :3, 3] - center[object_index][:, None]) / self.translation_scale
        g = torch.cat((poses[..., :3, 0], poses[..., :3, 1], translation), dim=-1)  # size [P, N, 9]
        P, N, _ = g.shape
        g = g.reshape(P * N, -1)
        c = c[object_index].repeat_interleave(N, dim=0)
        text_features = text_features.repeat_interleave(N, dim=0)

        _ts = torch.randint(1, self.n_T + 1, (P * N,), device=g.device)
        noise = torch.randn_like(g)
        g_t = self.sqrtab[_ts, None] * g + self.sqrtmab[_ts, None] * noise
        context_mask = (torch.rand(P * N, 1, device=g.device) >= self.drop_prob).float()    # drop the conditions randomly
        pose_loss = F.mse_loss(self.posenet(g_t, c, text_features, context_mask, _ts / self.n_T), noise)
        return affordance_loss, pose_loss

    @torch.no_grad()
    def detect_and_sample(self, xyz, text, n_sample, guide_w):
        """Detect the affordance region and sample poses, as in 'Classifier-Free Diffusion Guidance'.

        Args:
            xyz: one point cloud, size [1, 2048, 3]
            text: the affordance
            n_sample: number of poses
            guide_w: guidance scale

        Returns:
            affordance prediction, size [1, 2048]
            poses as [quaternion, translation], size [n_sample, 7]
        """
        point_features, c, center = self.encode(xyz)
        text_features = self.text_encoder(text)
        affordance_prediction = self.affordance_log_prob(point_features, text_features).argmax(dim=1)

        # First half of the batch is conditioned, second half is context-free
        c = c.expand(2 * n_sample, -1)
        text_features = text_features.expand(2 * n_sample, -1)
        context_mask = torch.ones((2 * n_sample, 1), device=xyz.device)
        context_mask[n_sample:] = 0.

        g = torch.randn((n_sample, 9), device=xyz.device)
        for i in range(self.n_T, 0, -1):
            _t = torch.full((2 * n_sample,), i / self.n_T, device=xyz.device)
            eps1, eps2 = self.posenet(g.repeat(2, 1), c, text_features, context_mask, _t).chunk(2)
            eps = (1 + guide_w) * eps1 - guide_w * eps2
            z = torch.randn_like(g) if i > 1 else 0.
            g = self.oneover_sqrta[i] * (g - eps * self.mab_over_sqrtmab[i]) + self.sqrt_beta_t[i] * z

        # Make the two columns orthonormal to get the rotation matrix
        x = F.normalize(g[:, :3], dim=1)
        y = F.normalize(g[:, 3:6] - (x * g[:, 3:6]).sum(dim=1, keepdim=True) * x, dim=1)
        rotation = torch.stack((x, y, torch.linalg.cross(x, y)), dim=2)
        translation = g[:, 6:] * self.translation_scale + center
        poses = np.concatenate((R.from_matrix(rotation.cpu().numpy()).as_quat(), translation.cpu().numpy()), axis=1)
        return affordance_prediction.cpu().numpy(), poses.astype(np.float32)

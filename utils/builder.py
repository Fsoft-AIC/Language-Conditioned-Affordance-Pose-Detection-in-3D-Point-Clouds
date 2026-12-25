import torch
from torch.optim import SGD, Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR, MultiStepLR, StepLR
from torch.utils.data import DataLoader, DistributedSampler

from dataset import ThreeDAPDataset
from models import DetectionDiffusion, precompute_fps

optimizer_pool = {
    'sgd': SGD,
    'adam': Adam,
}

scheduler_pool = {
    'step': StepLR,
    'cos': CosineAnnealingLR,
    'lr_lambda': LambdaLR,
    'multi_step': MultiStepLR,
}


def build_model(cfg):
    """Build the model from the configuration."""
    return DetectionDiffusion(**cfg.model)


def build_dataset(cfg):
    """Build the training set, with its precomputed point samplings."""
    train_set = ThreeDAPDataset(cfg.data.data_path, mode='train', seed=cfg.seed)
    if cfg.data.fps_cache:
        train_set.fps_cache = precompute_fps(torch.from_numpy(train_set.point_clouds).cuda(), cfg.data.fps_cache)
    return train_set


def build_loader(cfg, train_set, num_gpu=1):
    """Build the training loader. The batch is split evenly over the GPUs."""
    batch_size, drop_last = cfg.training_cfg.batch_size, cfg.training_cfg.drop_last
    if batch_size % num_gpu != 0:
        raise ValueError(f"The batch size {batch_size} must be divisible by the number of GPUs {num_gpu}!")
    sampler = DistributedSampler(train_set, shuffle=True, seed=cfg.seed, drop_last=drop_last) if num_gpu > 1 else None
    return DataLoader(train_set, batch_size=batch_size // num_gpu, shuffle=sampler is None, sampler=sampler,
                      drop_last=drop_last, num_workers=cfg.training_cfg.num_workers, collate_fn=train_set.collate_fn)


def build_optimizer(cfg, model):
    """Build the optimizer and the learning rate scheduler, which is None if the configuration has none."""
    optimizer_info = dict(cfg.optimizer)
    optimizer = optimizer_pool[optimizer_info.pop('type')](model.parameters(), **optimizer_info)
    scheduler = None
    if cfg.scheduler:
        scheduler_info = dict(cfg.scheduler)
        scheduler = scheduler_pool[scheduler_info.pop('type')](optimizer, **scheduler_info)
    return optimizer, scheduler

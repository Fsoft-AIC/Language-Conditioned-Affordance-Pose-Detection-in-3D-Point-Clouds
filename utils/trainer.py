import copy
from os.path import join as opj

import torch
from tqdm import tqdm


def to_cuda(value):
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, (list, tuple)):
        return [to_cuda(v) for v in value]
    return value    # strings


class Trainer:
    """Training loop.

    With several GPUs, each of them runs one Trainer on its part of every batch.
    Only the one with rank 0 prints and saves checkpoints.
    """
    def __init__(self, cfg, model, train_loader, optimizer, scheduler, logger, rank=0):
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.logger = logger
        self.rank = rank
        self.epoch = 0
        self.num_updates = 0
        self.ema_decay = cfg.training_cfg.ema_decay
        self.raw_model = getattr(model, 'module', model)    # without the multi-GPU wrapper
        self.saved_model = copy.deepcopy(self.raw_model) if self.ema_decay else self.raw_model

    @torch.no_grad()
    def update_ema(self):
        """Update the exponential moving average of the weights, which is the model that is saved."""
        self.num_updates += 1
        decay = min(self.ema_decay, self.num_updates / (self.num_updates + 9))    # shorter average at the beginning
        weights = self.raw_model.state_dict()
        for name, average in self.saved_model.state_dict().items():
            if average.is_floating_point():
                average.lerp_(weights[name], 1 - decay)
            else:
                average.copy_(weights[name])

    def train_epoch(self):
        self.model.train()
        self.logger.cprint(f"Epoch({self.epoch}) begin training........")
        if hasattr(self.train_loader.sampler, 'set_epoch'):     # new shuffle of the data over the GPUs
            self.train_loader.sampler.set_epoch(self.epoch)
        pbar = tqdm(self.train_loader, disable=self.rank != 0)
        for batch in pbar:
            self.optimizer.zero_grad()
            affordance_loss, pose_loss = self.model(**{k: to_cuda(v) for k, v in batch.items()})
            (affordance_loss + pose_loss).backward()
            self.optimizer.step()
            if self.ema_decay and self.rank == 0:
                self.update_ema()
            pbar.set_description(f'Affordance loss: {affordance_loss.item():.5f}, Pose loss: {pose_loss.item():.5f}')

        if self.scheduler is not None:
            self.scheduler.step()

        self.logger.cprint(f"\nEpoch {self.epoch}, Last Affordance loss: {affordance_loss.item():.5f}, "
                           f"Last Pose loss: {pose_loss.item():.5f}")
        self.epoch += 1
        self.save('current_model.t7')
        save_interval = self.cfg.training_cfg.save_interval
        if save_interval and self.epoch % save_interval == 0:
            self.save(f'epoch_{self.epoch:03d}.t7')

    def save(self, name):
        if self.rank == 0:
            torch.save(self.saved_model.state_dict(), opj(self.cfg.log_dir, name))

    def run(self):
        while self.epoch < self.cfg.training_cfg.epoch:
            self.train_epoch()

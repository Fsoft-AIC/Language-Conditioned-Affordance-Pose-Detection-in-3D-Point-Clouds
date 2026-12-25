import argparse
import os
import socket
from os.path import join as opj

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from gorilla.config import Config
from torch.nn.parallel import DistributedDataParallel

from utils import IOStream, Trainer, build_dataset, build_loader, build_model, build_optimizer, set_random_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--config", required=True, help="train config file path")
    return parser.parse_args()


def main(rank, num_gpu, port, args):
    """Training process of one GPU."""
    cfg = Config.fromfile(args.config)
    torch.cuda.set_device(rank)
    if num_gpu > 1:
        dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{port}', rank=rank, world_size=num_gpu)

    logger = IOStream(opj(cfg.log_dir, 'run.log') if rank == 0 else None)
    logger.cprint(f'Use {num_gpu} GPUs: {os.environ["CUDA_VISIBLE_DEVICES"]}')
    logger.cprint(f'Set seed to {cfg.seed}')
    set_random_seed(cfg.seed)
    model = build_model(cfg).cuda()
    if num_gpu > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DistributedDataParallel(model, device_ids=[rank])
        set_random_seed(cfg.seed + rank)    # different noise on each GPU

    train_loader = build_loader(cfg, build_dataset(cfg), num_gpu)
    optimizer, scheduler = build_optimizer(cfg, model)
    Trainer(cfg, model, train_loader, optimizer, scheduler, logger, rank).run()
    if num_gpu > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    args = parse_args()
    # CUDA_VISIBLE_DEVICES has priority over the configuration if it is set
    gpus = os.environ.setdefault("CUDA_VISIBLE_DEVICES", Config.fromfile(args.config).training_cfg.gpu)
    num_gpu = len(gpus.split(','))
    if num_gpu > 1:
        with socket.socket() as s:      # find a free port for the communication between the processes
            s.bind(('127.0.0.1', 0))
            port = s.getsockname()[1]
        mp.spawn(main, args=(num_gpu, port, args), nprocs=num_gpu)
    else:
        main(0, 1, None, args)

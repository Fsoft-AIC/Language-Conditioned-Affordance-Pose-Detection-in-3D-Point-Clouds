import argparse
import os
import pickle
from os.path import join as opj

import torch
from gorilla.config import Config
from tqdm import tqdm

from dataset import split_data
from utils import build_model, set_random_seed

GUIDE_W = 0.2       # guidance scale
NUM_POSES = 2000    # number of poses to generate per object-affordance pair


def parse_args():
    parser = argparse.ArgumentParser(description="Detect affordance and poses")
    parser.add_argument("--config", required=True, help="test config file path")
    parser.add_argument("--checkpoint", required=True, help="path to checkpoint model")
    parser.add_argument("--test_data", required=True, help="path to test_data")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = Config.fromfile(args.config)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", cfg.training_cfg.gpu)     # the first one is used
    model = build_model(cfg).cuda()
    print("Loading checkpoint....")
    model.load_state_dict(torch.load(args.checkpoint))
    model.eval()
    set_random_seed(cfg.seed)

    with open(args.test_data, 'rb') as f:
        shape_data = split_data(pickle.load(f), "test", cfg.seed)

    print("Detecting")
    for shape in tqdm(shape_data):
        xyz = torch.from_numpy(shape['full_shape']['coordinate']).unsqueeze(0).float().cuda()
        shape['result'] = {text: list(model.detect_and_sample(xyz, text, NUM_POSES, guide_w=GUIDE_W))
                           for text in shape['affordance']}

    with open(opj(cfg.log_dir, 'result.pkl'), 'wb') as f:
        pickle.dump(shape_data, f)

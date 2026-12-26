import os
from os.path import join as opj

exp_name = 'detectiondiffusion'
seed = 1
log_dir = opj("./log/", exp_name)
os.makedirs(log_dir, exist_ok=True)

scheduler = None    # learning rate scheduler, e.g. dict(type='step', step_size=300, gamma=0.5)

optimizer = dict(
    type='adam',
    lr=1e-3,
    betas=(0.9, 0.999),
    eps=1e-08,
    weight_decay=1e-5,
)

model = dict(
    text_encoder='clip',    # 'clip' or 'mpnet'
    background_text='none',
    betas=[1e-4, 0.02],
    n_T=1000,
    drop_prob=0.1,
    translation_scale=0.1,  # typical distance (m) of the grippers to the object center
)

training_cfg = dict(
    batch_size=16,      # number of objects, in total over all GPUs
    drop_last=True,     # skip the last batch of an epoch, which has only 8 of the 120 training objects
    epoch=900,          # one epoch is 7 steps
    gpu='0,1',          # e.g. '0' for one GPU, '0,1' for two
    num_workers=0,      # the data are in memory, and starting workers takes longer than an epoch
    ema_decay=0.999,    # moving average of the weights, which is saved as the model; None to disable
    save_interval=100,  # keep a separate checkpoint every 100 epochs
)

data = dict(
    data_path="./data/full_shape_release.pkl",
    fps_cache=16,       # number of precomputed point samplings per object, 0 to disable
)

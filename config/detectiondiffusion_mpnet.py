import os
from os.path import join as opj

_base_ = './detectiondiffusion.py'  # the other settings are the same

exp_name = 'detectiondiffusion_mpnet'
log_dir = opj("./log/", exp_name)
os.makedirs(log_dir, exist_ok=True)

model = dict(text_encoder='mpnet')

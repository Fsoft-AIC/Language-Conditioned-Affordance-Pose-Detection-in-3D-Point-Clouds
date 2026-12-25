import random

import numpy as np
import torch


class IOStream:
    """Print to the screen and to a file. Without a path, do nothing (for all but the first GPU process)."""
    def __init__(self, path=None):
        self.f = open(path, 'a') if path else None

    def cprint(self, text):
        if self.f is not None:
            print(text)
            self.f.write(text + '\n')
            self.f.flush()


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

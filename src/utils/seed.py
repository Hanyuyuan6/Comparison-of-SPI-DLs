import random
import os
import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = True):
    """Seed Python, NumPy and PyTorch.

    With ``deterministic``, also use the deterministic cuDNN and PyTorch algorithms, which is slightly
    slower; operators without a deterministic version only raise a warning.
    """
    if deterministic:
        # for deterministic CUDA matrix products; set before the first CUDA call, and a value set by the
        # user is kept
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    """DataLoader ``worker_init_fn``: seed NumPy and ``random`` from torch's per-worker seed, so that
    augmentation and shuffling are reproducible.
    """
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

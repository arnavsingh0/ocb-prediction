"""Random seed management and configuration loading."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> Dict[str, Any]:
    cfg = OmegaConf.load(config_path)
    return OmegaConf.to_container(cfg, resolve=True)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    logger.info("Global random seed set to %d", seed)

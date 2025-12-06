from dataclasses import dataclass


@dataclass
class TrainConfig:
    data_dir: str = "./data"
    batch_size_per_core: int = 64
    num_epochs: int = 800
    lr: float = 2e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    timesteps: int = 1000
    beta_start: float = 1e-4
    beta_end: float = 2e-2
    log_every: int = 100
    ckpt_every: int = 5000
    sample_every: int = 10000
    output_dir: str = "./outputs"
    seed: int = 42
    num_workers: int = 8

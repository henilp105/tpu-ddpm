import torch
from torch.utils.data import DataLoader, DistributedSampler
import torchvision.transforms as T
import torchvision.datasets as dsets


def get_cifar10_dataloader(
    data_dir: str,
    batch_size_per_core: int,
    world_size: int,
    rank: int,
    num_workers: int = 4,
) -> DataLoader:
    transform = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Lambda(lambda x: x * 2.0 - 1.0),
        ]
    )

    dataset = dsets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    sampler = DistributedSampler(dataset, shuffle=True, num_replicas=world_size, rank=rank)
    loader = DataLoader(
        dataset,
        batch_size=batch_size_per_core,
        sampler=sampler,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader

"""Generate the benchmark partitions from the dataset directory:

python generate_Cifar10.py iid balance - --output-dir Cifar10_iid
python generate_Cifar10.py noniid - dir --alpha 0.5 --output-dir Cifar10_dir05
python generate_Cifar10.py noniid - dir --alpha 0.1 --output-dir Cifar10_dir01
"""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from utils.dataset_utils import check, separate_data, split_data, save_file


def generate_dataset(dir_path, num_clients, niid, balance, partition, alpha=0.1, seed=42):
    root = Path(dir_path)
    config_path = root / "config.json"
    train_path = str(root / "train") + "/"
    test_path = str(root / "test") + "/"
    if check(config_path, train_path, test_path, num_clients, niid, balance, partition,
             alpha=alpha, seed=seed):
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    cache = Path(__file__).resolve().parent / "Cifar10" / "rawdata"
    train = CIFAR10(root=cache, train=True, download=True)
    test = CIFAR10(root=cache, train=False, download=True)
    images = np.concatenate([train.data, test.data]).transpose(0, 3, 1, 2)
    labels = np.array(train.targets + test.targets)
    num_classes = len(np.unique(labels))

    # Split indices first to avoid keeping multiple float32 copies of all images.
    order = np.arange(len(labels))
    if not niid:
        # Mix the original train/test order within each class before allocation.
        np.random.shuffle(order)
    indices, y, statistic = separate_data(
        (order, labels[order]), num_clients, num_classes, niid, balance,
        partition, class_per_client=2, alpha=alpha)
    train_data, test_data = split_data(indices, y)
    for client in train_data + test_data:
        x = images[client["x"]].astype(np.float32)
        x /= 255.0
        x -= 0.5
        x /= 0.5
        client["x"] = x

    save_file(config_path, train_path, test_path, train_data, test_data, num_clients,
              num_classes, statistic, niid, balance, partition, alpha=alpha, seed=seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("distribution", choices=["iid", "noniid"])
    parser.add_argument("balance", choices=["balance", "-"])
    parser.add_argument("partition", choices=["pat", "dir", "exdir", "-"])
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("Cifar10"))
    args = parser.parse_args()
    generate_dataset(args.output_dir, args.num_clients, args.distribution == "noniid",
                     args.balance == "balance", None if args.partition == "-" else args.partition,
                     args.alpha, args.seed)

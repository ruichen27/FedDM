"""Image datasets, client partitions and models for FedDM."""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset
from torchvision import datasets


def cifar(args, test_only=False):
    cls = datasets.CIFAR10 if args.dataset == 'cifar10' else datasets.CIFAR100
    root = Path(args.data_root)
    if not (root / cls.base_folder).is_dir():
        root = root / args.dataset

    def load(train):
        ds = cls(str(root), train=train, download=args.download)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous().to(args.device)
        x = x.float().div_(255).sub_(0.5).div_(0.5)
        y = torch.tensor(ds.targets, device=args.device)
        return TensorDataset(x, y)
    return load(False) if test_only else (load(True), load(False))


def read_partition(args, n):
    record = json.loads(Path(args.partition).read_text())
    for key in ['dataset', 'num_users', 'iid'] + ([] if args.iid else ['data_beta']):
        if record[key] != getattr(args, key):
            raise ValueError(f'Partition mismatch: {key}')
    if not args.iid and record.get('noniid_case', 5) != 5:
        raise ValueError('Expected a Dirichlet non-IID partition')
    groups = {int(i): v for i, v in record['train_data'].items()}
    if (set(groups) != set(range(args.num_users)) or not all(groups.values())
            or sorted(j for group in groups.values() for j in group) != list(range(n))):
        raise ValueError('Partition must cover the training set exactly once')
    return groups


def partition(labels, users, iid, beta, seed):
    rng = np.random.RandomState(seed)
    n = len(labels)
    if not 1 <= users <= n:
        raise ValueError('Invalid client count')
    if iid:
        return {i: ids.tolist() for i, ids in enumerate(np.array_split(rng.permutation(n), users))}
    # Same class-wise allocation and soft size cap as dataset_utils.separate_data.
    for _ in range(1000):
        groups = {i: [] for i in range(users)}
        for c in np.unique(labels):
            indices = rng.permutation(np.flatnonzero(labels == c))
            probs = rng.dirichlet(np.full(users, beta))
            probs *= [len(g) < n / users for g in groups.values()]
            if not probs.sum():
                break
            cuts = (np.cumsum(probs / probs.sum())[:-1] * len(indices)).astype(int)
            for group, ids in zip(groups.values(), np.split(indices, cuts)):
                group.extend(ids.tolist())
        else:
            if min(map(len, groups.values())) >= min(10, n // users):
                for group in groups.values():
                    rng.shuffle(group)
                return groups
    raise ValueError('Could not generate a nonempty partition. Supply --partition.')


def build_model(args):
    from models.Nets import CNNCifar, VGG16
    from models.resnetcifar import ResNet18_cifar10
    if args.model == 'cnn':
        model = CNNCifar(args)
        if args.dataset == 'tinyimagenet':
            model.fc1 = torch.nn.Linear(16 * 13 * 13, 120)
        return model
    if args.model == 'resnet18':
        return ResNet18_cifar10(num_classes=args.num_classes)
    if args.model in ('vgg', 'vgg16'):
        model = VGG16(args)
        model.features[-1] = torch.nn.AdaptiveAvgPool2d(1)
        return model
    if args.model in ('vit', 'vit_small'):
        from torchvision.models.vision_transformer import VisionTransformer
        return VisionTransformer(image_size=64 if args.dataset == 'tinyimagenet' else 32,
                                 patch_size=4, num_layers=12, num_heads=6, hidden_dim=384,
                                 mlp_dim=1536, num_classes=args.num_classes)
    raise ValueError(f'Unsupported model: {args.model}')


def prepare(args):
    if args.dataset == 'tinyimagenet':
        train, test = tiny_imagenet(args)
        labels = np.asarray(train.targets)
    else:
        train, test = cifar(args)
        labels = train.tensors[1].cpu().numpy()
    if args.partition:
        groups = read_partition(args, len(train))
    else:
        groups = partition(labels, args.num_users, args.iid, args.data_beta, args.seed)
    setting = 'iid' if args.iid else f'beta{args.data_beta}'
    tag = f'{args.model}_{args.dataset}_{setting}_seed{args.seed}'
    directory = Path(args.output_dir or f'runs/{tag}_{datetime.now():%Y%m%d_%H%M%S_%f}')
    model = build_model(args)
    directory.mkdir(exist_ok=False, parents=True)
    args.output_dir = str(directory)
    record = {k: getattr(args, k) for k in ('dataset', 'num_users', 'iid', 'noniid_case', 'data_beta')}
    (directory / 'partition.json').write_text(json.dumps(dict(record, train_data=groups)))
    print(f'{tag}  alpha={args.alpha}  output={directory}', flush=True)
    return model, train, test, groups


def tiny_imagenet(args):
    """Original Tiny-ImageNet directory. Use labeled validation as the global test."""
    from torchvision import transforms
    root = Path(args.data_root) / 'tiny-imagenet-200'
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5]*3, [0.5]*3)])
    train = datasets.ImageFolder(root / 'train', transform=transform)
    ann = root / 'val' / 'val_annotations.txt'
    samples = []
    for line in ann.read_text().splitlines():
        file, wnid, *_ = line.split()
        samples.append((root / 'val' / 'images' / file, train.class_to_idx[wnid]))
    if (len(train.classes), len(train), len(samples)) != (200, 100000, 10000):
        raise ValueError('Incomplete Tiny-ImageNet dataset')
    return train, TinyValidation(samples, transform)


class TinyValidation(torch.utils.data.Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from torchvision.datasets.folder import default_loader
        path, label = self.samples[index]
        return self.transform(default_loader(str(path))), label

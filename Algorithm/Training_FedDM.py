"""FedDM, Algorithm 1 in FedDM_R2(no-marked).tex."""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import torch
from utils.augmentation import training_inputs
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


def mutation_strength(alpha, t, rounds):
    return alpha * (rounds - t - 1) / (rounds - 1) if rounds > 1 else 0.0


def round_lr(args, t):
    if not getattr(args, 'late_decay', False):
        return args.lr
    return args.lr * 0.1 ** sum(t >= args.epochs * s for s in (0.8, 0.95))


def local_log_counts(dataset, indices, args):
    """Smoothed train-only class prior. The common log denominator cancels in CE."""
    if isinstance(dataset, TensorDataset):
        labels = dataset.tensors[1][indices]
    else:
        labels = torch.as_tensor([dataset.targets[i] for i in indices])
    counts = torch.bincount(labels, minlength=args.num_classes)
    return counts.to(args.device, dtype=torch.float32).log1p()


@torch.no_grad()
def initialize_client(model, global_state, previous, strength):
    model.load_state_dict(global_state)
    if previous is not None and strength:
        for name, param in model.named_parameters():
            param.lerp_(previous[name].to(param.device), strength)
        for name, buf in model.named_buffers():
            if name in previous and buf.is_floating_point():
                buf.lerp_(previous[name].to(buf.device), strength)


@torch.no_grad()
def accumulate(total, state, weight):
    """Streaming weighted average. Keep integer BN counters integral."""
    for name, value in state.items():
        if value.is_floating_point():
            if name in total:
                total[name].add_(value, alpha=weight)
            else:
                total[name] = value * weight
        elif name not in total:
            total[name] = value.clone()
        else:
            torch.maximum(total[name], value, out=total[name])


def batches(dataset, indices, size):
    if isinstance(dataset, TensorDataset):
        x, y = dataset.tensors
        if indices is None:
            yield from zip(x.split(size), y.split(size))
        else:
            ids = torch.as_tensor(indices, device=x.device)
            ids = ids[torch.randperm(len(ids), device=x.device)]
            for batch in ids.split(size):
                yield x.index_select(0, batch), y.index_select(0, batch)
    else:
        subset = dataset if indices is None else Subset(dataset, indices)
        yield from DataLoader(subset, batch_size=size, shuffle=indices is not None)


def logits(model, x):
    output = model(x)
    return output['output'] if isinstance(output, dict) else output


class LocalUpdate_FedDM:
    def __init__(self, args, dataset, idxs, verbose=False):
        self.args = args
        self.dataset = dataset
        self.indices = list(idxs)

    def train(self, net):
        args = self.args
        net.train()
        if args.optimizer == 'sgd':
            optimizer = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=args.momentum,
                                        weight_decay=getattr(args, 'weight_decay', 0.0))
        elif args.optimizer == 'adam':
            optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
        elif args.optimizer == 'adaBelief':
            from optimizer.Adabelief import AdaBelief
            optimizer = AdaBelief(net.parameters(), lr=args.lr)
        else:
            raise ValueError(args.optimizer)
        prior = None
        if getattr(args, 'local_prior', False):
            prior = local_log_counts(self.dataset, self.indices, args)
        for _ in range(args.local_ep):
            for x, y in batches(self.dataset, self.indices, args.local_bs):
                optimizer.zero_grad(set_to_none=True)
                x = training_inputs(x.to(args.device), args)
                if getattr(args, 'channels_last', False):
                    x = x.contiguous(memory_format=torch.channels_last)
                pred = logits(net, x)
                loss = F.cross_entropy(pred if prior is None else pred + prior, y.to(args.device))
                loss.backward()
                optimizer.step()
        return net.state_dict()


@torch.inference_mode()
def evaluate(model, dataset, args):
    model.eval()
    correct = torch.zeros((), device=args.device, dtype=torch.long)
    loss = torch.zeros((), device=args.device)
    for x, y in batches(dataset, None, args.bs):
        y = y.to(args.device)
        if getattr(args, 'channels_last', False):
            x = x.contiguous(memory_format=torch.channels_last)
        pred = logits(model, x.to(args.device))
        correct += (pred.argmax(1) == y).sum()
        loss += F.cross_entropy(pred, y, reduction='sum')
    if not torch.isfinite(loss):
        raise FloatingPointError('Non-finite global test loss')
    return 100 * correct.item() / len(dataset), loss.item() / len(dataset)


def FedDM(args, net_glob, dataset_train, dataset_test, dict_users):
    if not 0 < args.frac <= 1 or min(args.epochs, args.local_ep, args.local_bs, args.bs) < 1:
        raise ValueError('Invalid client fraction or training schedule')
    if args.num_users < 1 or any(i not in dict_users or len(dict_users[i]) == 0
                                 for i in range(args.num_users)):
        raise ValueError('Each client must have training samples')
    alpha = getattr(args, 'alpha', None)
    if alpha is None:
        alpha = getattr(args, 'radius', 0.8)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError('FedDM requires a finite nonnegative alpha')
    k = max(1, int(args.frac * args.num_users))
    rng = np.random.RandomState(args.seed)
    net_glob.to(args.device)
    if getattr(args, 'channels_last', False):
        net_glob.to(memory_format=torch.channels_last)
    client = copy.deepcopy(net_glob)
    cache = {}
    cache_device = args.device if getattr(args, 'cache_device', 'cpu') == 'model' else 'cpu'
    history = []
    directory = Path(getattr(args, 'output_dir', None) or 'runs/feddm')
    directory.mkdir(parents=True, exist_ok=True)
    config = dict(vars(args), alpha=alpha, torch_version=torch.__version__)
    (directory / 'config.json').write_text(json.dumps(config, default=str, indent=2))
    with (directory / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['round', 'alpha_t', 'accuracy_pct', 'loss', 'clients', 'lr'])
        for t in range(args.epochs):
            local_args = copy.copy(args)
            local_args.lr = round_lr(args, t)
            ids = rng.choice(args.num_users, k, replace=False).tolist()
            count = sum(len(dict_users[i]) for i in ids)
            strength = mutation_strength(alpha, t, args.epochs)
            global_state = net_glob.state_dict()
            total = {}
            for i in ids:
                # An absent client keeps its cache. A returning client consumes
                # its own previous parameters and replaces them after SGD.
                initialize_client(client, global_state, cache.pop(i, None), strength)
                state = LocalUpdate_FedDM(local_args, dataset_train, dict_users[i]).train(client)
                weight = 1 / k if getattr(args, 'uniform_clients', False) else len(dict_users[i]) / count
                accumulate(total, state, weight)
                # No history is needed by the final round (strength == 0).
                if alpha and t + 2 < args.epochs:
                    items = state.items() if getattr(args, 'mutate_buffers', False) else client.named_parameters()
                    cache[i] = {n: p.detach().to(cache_device, copy=True)
                                for n, p in items if p.is_floating_point()}
            net_glob.load_state_dict(total)
            acc, loss = evaluate(net_glob, dataset_test, args)
            history.append(acc)
            writer.writerow([t + 1, strength, acc, loss, ids, local_args.lr])
            stream.flush()
            if getattr(args, 'verbose', False) or t == 0 or (t + 1) % 10 == 0 or t + 1 == args.epochs:
                print(f'[{t+1}/{args.epochs}] acc={acc:.2f}% loss={loss:.4f}', flush=True)
    torch.save(net_glob.state_dict(), directory / 'final.pt')
    return history

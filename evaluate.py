"""Evaluate a saved FedDM model on the full test set."""
import argparse
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch

from Algorithm.Training_FedDM import evaluate
from utils.vision import build_model, cifar, tiny_imagenet


def evaluate_run(folder, data_root):
    args = SimpleNamespace(**json.loads((folder / 'config.json').read_text()))
    args.data_root = data_root
    args.download = False
    args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(args).to(args.device)
    if getattr(args, 'channels_last', False):
        model.to(memory_format=torch.channels_last)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='TypedStorage is deprecated', module=r'torch\._utils')
        state = torch.load(folder / 'final.pt', map_location=args.device, weights_only=True)
    model.load_state_dict(state)
    test = tiny_imagenet(args)[1] if args.dataset == 'tinyimagenet' else cifar(args, test_only=True)
    accuracy, loss = evaluate(model, test, args)
    print(f'{folder.name} acc={accuracy:.2f}% loss={loss:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--data_root', default='data')
    opts = parser.parse_args()
    evaluate_run(opts.folder, opts.data_root)

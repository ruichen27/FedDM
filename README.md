# FedDM

A single-machine PyTorch implementation of [FedDM: Directed Mutation for Federated Learning under Data Heterogeneity](FedDM_R2/FedDM_R2%28no-marked%29.tex).

Each client keeps its most recent local model. When selected again, the client shifts the current global parameters toward its saved parameters before training. The shift decreases linearly to zero in the final round. The server averages the participating clients' models in proportion to their local sample counts.

## Quick start

Run the following commands from the project root.

```bash
conda create -n feddm python=3.10 -y
conda activate feddm
python -m pip install -r requirements.txt
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
```

[requirements.txt](requirements.txt) specifies PyTorch 2.3.x, torchvision 0.18.x, and NumPy 1.26.x. The experiments were also run with PyTorch 2.0.1+cu118, torchvision 0.15.2+cu118, and NumPy 1.26.4. If CUDA is unavailable, check the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/) for compatible builds. Use `--gpu -1` to train on CPU.

Download CIFAR-10 and run a two-round smoke test with a small CNN.

```bash
python main_fed.py --download --model cnn --epochs 2 --frac 0.02 --local_ep 1
```

Start the default **ResNet-18 on CIFAR-10** experiment.

```bash
python main_fed.py
```

## Training defaults

FedDM runs for 300 communication rounds with seed 1. Each round, the server samples 10 of 100 clients without replacement. Each selected client trains for 5 local epochs.

| Setting | Default |
|---|---|
| Client partition | Non-IID, Dirichlet concentration 0.5 |
| Training / evaluation batch size | 50 / 128 |
| Local optimizer | SGD with momentum 0.9 and weight decay 0.0005 |
| Learning rate | 0.01 for rounds 1–240, 0.001 for 241–285, 0.0001 for 286–300 |
| Loss | Cross-entropy |
| Training augmentation | Random crop with 4 pixels of reflection padding and a 50% chance of horizontal flipping |

The default `augmented` recipe applies to FedDM image classification with SGD. Evaluation uses the full held-out dataset without random augmentation.

## Datasets

| `--dataset` | Default directory | Classes | Evaluation split |
|---|---|---:|---|
| `cifar10` | `data/cifar10/cifar-10-batches-py/` | 10 | Test |
| `cifar100` | `data/cifar100/cifar-100-python/` | 100 fine labels | Test |
| `tinyimagenet` | `data/tiny-imagenet-200/` | 200 | Labeled validation |

Use `--data_root` to change the default `data/` directory. Both CIFAR datasets support `--download`. For Tiny-ImageNet, keep the original `train/`, `val/images/`, and `val/val_annotations.txt` layout.

## Client partitions

Only training samples are split among clients. By default, the program generates a partition from the seed and saves it in the run directory. For non-IID splits, it samples client proportions separately for each class and applies a soft cap on client size.

Choose a different Dirichlet concentration or enable IID sampling.

```bash
python main_fed.py --data_beta 0.1
python main_fed.py --data_beta 1.0
python main_fed.py --iid 1
```

To keep client data fixed across seeds, reuse the first run's `partition.json`. The dataset, client count, IID flag, and non-IID concentration must match.

```bash
python main_fed.py --output_dir runs/aug_beta05
python main_fed.py --seed 2 --partition runs/aug_beta05/partition.json --output_dir runs/aug_beta05_seed2
```

## Outputs and evaluation

Training creates a timestamped directory under `runs/` unless you specify a new directory with `--output_dir`. Each run saves its configuration in `config.json`, client indices in `partition.json`, per-round metrics in `metrics.csv`, and final global weights in `final.pt`.

The console shows the first round, every tenth round, and the final round. Use `--verbose` to print every round.

To evaluate a saved model, pass the directory containing `config.json` and `final.pt`. The script prints the run name, accuracy, and loss.

```bash
python evaluate.py runs/aug_beta05
```

## Batch runs

Run ResNet-18 on CIFAR-10 across all four partitions, or select a subset.

```bash
python run_resnet_adjusted.py
python run_resnet_adjusted.py beta0.5 iid
```

The batch script evaluates existing checkpoints and trains missing ones. It generates partitions from the seed unless you supply `--split_dir`. That directory must contain a JSON file for each requested setting, named `beta0.1.json`, `beta0.5.json`, `beta1.0.json`, or `iid.json`.

## Common options

| Option | Purpose |
|---|---|
| `--model` | Choose `cnn`, `vgg16`, `resnet18`, or `vit_small`. Their default mutation strengths are 0.4, 0.6, 0.8, and 0.8, respectively. |
| `--alpha 0` | Disable the history-based shift in client initialization. |
| `--epochs`, `--local_ep` | Set communication rounds and local epochs per round. |
| `--local_bs`, `--bs` | Set training and evaluation batch sizes. |
| `--cache_device` | Store client history on the CPU by default. Use `model` to keep it on the model's device. |
| `--uniform_clients` | Give each participating client equal weight during aggregation. |
| `--mutate_buffers` | Apply the initialization shift to floating-point buffers as well as parameters. |

Run `python main_fed.py --help` for the full list of options.


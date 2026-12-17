#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6

import argparse

def args_parser():
    parser = argparse.ArgumentParser()
    # federated arguments
    parser.add_argument('--epochs', type=int, default=None, help="rounds of training")
    parser.add_argument('--num_users', type=int, default=100, help="number of users: K")
    parser.add_argument('--frac', type=float, default=0.1, help="the fraction of clients: C")
    parser.add_argument('--local_ep', type=int, default=5, help="the number of local epochs: E")
    parser.add_argument('--local_bs', type=int, default=50, help="local batch size: B")
    parser.add_argument('--bs', type=int, default=128, help="test batch size")
    parser.add_argument('--optimizer', type=str, default='sgd', help='the optimizer')
    parser.add_argument('--lr', type=float, default=0.01, help="learning rate")
    parser.add_argument('--momentum', type=float, default=None, help="SGD momentum")
    parser.add_argument('--split', type=str, default='user', help="train-test split type, user or sample")
    parser.add_argument("--algorithm", type=str, default="FedDM")
    parser.add_argument("--limit_time", type=int, default=300000)

    # model arguments
    parser.add_argument('--model', type=str, default='resnet18', help='model name')
    parser.add_argument('--kernel_num', type=int, default=9, help='number of each kind of kernel')
    parser.add_argument('--kernel_sizes', type=str, default='3,4,5',
                        help='comma-separated kernel size to use for convolution')
    parser.add_argument('--norm', type=str, default='batch_norm', help="batch_norm, layer_norm, or None")
    parser.add_argument('--num_filters', type=int, default=32, help="number of filters for conv nets")
    parser.add_argument('--max_pool', type=str, default='True',
                        help="Whether use max pooling rather than strided convolutions")
    parser.add_argument('--use_project_head', type=int, default=0)
    parser.add_argument('--out_dim', type=int, default=256, help='the output dimension for the projection layer')

    # other arguments
    parser.add_argument('--dataset', type=str, default=None, help="name of dataset")
    parser.add_argument('--generate_data', type=int, default=0, help="whether generate new dataset")
    parser.add_argument('--iid', type=int, default=None, help='whether i.i.d or not')
    parser.add_argument('--noniid_case', type=int, default=0, help="non i.i.d case (1, 2, 3, 4)")
    parser.add_argument('--data_beta', type=float, default=0.5,
                        help='The parameter for the dirichlet distribution for data partitioning')
    parser.add_argument('--num_classes', type=int, default=None, help="number of classes")
    parser.add_argument('--num_channels', type=int, default=3, help="number of channels of imges")
    parser.add_argument('--gpu', type=int, default=0, help="GPU ID, -1 for CPU")
    parser.add_argument('--stopping_rounds', type=int, default=10, help='rounds of early stopping')
    parser.add_argument('--verbose', action='store_true', help='Print FedDM metrics every round')
    parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')

    parser.add_argument('--prox_alpha', type=float, default=0.01, help='The hypter parameter for the FedProx')
    parser.add_argument('--ensemble_alpha', type=float, default=0.2, help='The hypter parameter for the FedGKD')
    parser.add_argument('--temperature', type=float, default=0.5, help='the temperature parameter for contrastive loss')
    parser.add_argument('--model_buffer_size', type=int, default=1,
                        help='store how many previous models for contrastive loss')
    parser.add_argument('--pool_option', type=str, default='FIFO', help='FIFO or BOX')
    parser.add_argument('--sim_type', type=str, default='L1', help='Cluster Sampling: cosine or L1 or L2')
    parser.add_argument('--p', type=float, default=2.0, help='power for AT')
    parser.add_argument('--trans_beta', type=int, default=500, help='beta of FedAttTrans')

    # FedMut
    parser.add_argument('--radius', type=float, default=None)
    parser.add_argument('--min_radius', type=float, default=0.1)
    parser.add_argument('--mut_acc_rate', type=float, default=0.3)
    parser.add_argument('--mut_bound', type=int, default=50)


    parser.add_argument('--alpha', type=float, help='FedDM base mutation intensity')
    parser.add_argument('--data_root', default='data')
    parser.add_argument('--partition', help='existing train_data JSON')
    parser.add_argument('--output_dir', help='new experiment directory')
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--recipe', choices=['paper', 'augmented', 'adjusted'],
                        help='Default: augmented for FedDM image classification with SGD, paper otherwise')
    parser.add_argument('--crop_padding', type=int)
    parser.add_argument('--weight_decay', type=float)
    parser.add_argument('--late_decay', action=argparse.BooleanOptionalAction,
                        help='multiply SGD lr by 0.1 after 80%% and 95%% of rounds')
    parser.add_argument('--local_prior', action=argparse.BooleanOptionalAction,
                        help='add log(local count + 1) to training logits only')
    parser.add_argument('--channels_last', action='store_true')
    parser.add_argument('--uniform_clients', action='store_true', help='ablation: equal client weights')
    parser.add_argument('--mutate_buffers', action='store_true', help='ablation: interpolate floating BN buffers')
    parser.add_argument('--cache_device', choices=['cpu', 'model'], default='cpu',
                        help='keep FedDM client history on CPU or on the model device')
    parser.add_argument('--flip', action=argparse.BooleanOptionalAction,
                        help='random horizontal flips (default: on for image training)')
    args = parser.parse_args()
    paper = args.algorithm == 'FedDM'
    defaults = dict(epochs=300 if paper else 200, momentum=0.9 if paper else 0.5,
                    iid=0 if paper else 1, dataset='cifar10' if paper else 'cifar100')
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    classes = {'cifar10': 10, 'cifar100': 100, 'tinyimagenet': 200}
    supports_augmented = paper and args.dataset in classes and args.optimizer == 'sgd'
    if args.recipe is None:
        args.recipe = 'augmented' if supports_augmented else 'paper'
    enhanced = args.recipe != 'paper'
    if enhanced and not supports_augmented:
        parser.error('Enhanced recipes require FedDM with SGD on CIFAR or Tiny-ImageNet')
    for key, value in dict(crop_padding=4 if enhanced else 0,
                           weight_decay=0.0005 if enhanced else 0.,
                           late_decay=enhanced, local_prior=args.recipe == 'adjusted').items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.crop_padding < 0 or args.weight_decay < 0:
        parser.error('Padding and weight decay must be non-negative')
    if args.flip is None:
        args.flip = args.dataset.lower() != 'shakespeare'
    if args.num_classes is None:
        args.num_classes = classes.get(args.dataset, 100) if paper else 100
    if paper and args.dataset in classes and args.num_classes != classes[args.dataset]:
        parser.error('num_classes does not match the dataset')
    if args.alpha is None:
        args.alpha = args.radius if args.radius is not None else {
            'cnn': 0.4, 'vgg': 0.6, 'vgg16': 0.6}.get(args.model, 0.8)
    if args.radius is None:
        args.radius = 0.6
    if paper and args.dataset in classes:
        args.noniid_case = 0 if args.iid else 5
        if args.alpha < 0 or args.num_users < 1 or args.iid not in (0, 1) or args.data_beta <= 0:
            parser.error('Invalid FedDM parameters')
    return args

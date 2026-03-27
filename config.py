import argparse


def parse_train_args(parser):
    parser.add_argument('--dataset_name', type=str, default='Twibot-22')
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--interval', type=str, default='year')
    parser.add_argument('--early_stop', action='store_true')
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--temporal_head_config', type=int, default=4)
    parser.add_argument('--structural_head_config', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=512)
    parser.add_argument('--hidden_dim', type=int, default=128)
    parser.add_argument('--temporal_drop', type=float, default=0.6)
    parser.add_argument('--structural_drop', type=float, default=0.3)
    parser.add_argument('--structural_learning_rate', type=float, default=5e-5)
    parser.add_argument('--temporal_learning_rate', type=float, default=5e-6)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epoch', type=int, default=20)
    parser.add_argument('--window_size', type=int, default=-1)
    parser.add_argument('--contrastive_learning_rate', type=float, default=1e-3)
    return parser


def get_train_args():
    parser = argparse.ArgumentParser()
    parser = parse_train_args(parser)
    args = parser.parse_args()
    return args

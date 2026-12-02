"""
Batch-run SenseFi's time-sequence baselines and save results to a CSV.

Place this file in the root of the SenseFi repo (next to run.py), then e.g.:
    python run_timeseries.py                         # all 5 models x 2 datasets, paper epochs
    python run_timeseries.py --epochs 5              # quick smoke test
    python run_timeseries.py --datasets NTU-Fi_HAR --models GRU BiLSTM
"""
import argparse, csv, os, random, time
import numpy as np
import torch
import torch.nn as nn
from util import load_data_n_model

MODELS = ['RNN', 'GRU', 'LSTM', 'BiLSTM', 'CNN+GRU']
DATASETS = ['UT_HAR_data', 'NTU-Fi_HAR']


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(model, loader, epochs, device):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    for ep in range(epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            x, y = x.to(device), y.long().to(device)
            opt.zero_grad()
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            total += len(y)
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs:
            print(f'  epoch {ep+1}/{epochs}  train_acc={correct/total:.4f}  loss={loss_sum/total:.4f}')


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total, correct = 0, 0
    start = time.time()
    for x, y in loader:
        x, y = x.to(device), y.long().to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += len(y)
    elapsed = time.time() - start
    return correct / total, elapsed / total * 1000  # accuracy, ms per sample


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='./Data/')
    p.add_argument('--datasets', nargs='+', default=DATASETS, choices=DATASETS + ['NTU-Fi-HumanID', 'Widar'])
    p.add_argument('--models', nargs='+', default=MODELS, choices=MODELS)
    p.add_argument('--epochs', type=int, default=None, help='override SenseFi default epochs (for quick tests)')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='results_timeseries.csv')
    args = p.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    new_file = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(['dataset', 'model', 'epochs', 'seed', 'test_acc', 'params_M',
                        'train_time_s', 'infer_ms_per_sample', 'device'])
        for ds in args.datasets:
            for m in args.models:
                set_seed(args.seed)
                train_loader, test_loader, model, default_epochs = load_data_n_model(ds, m, args.root)
                epochs = args.epochs or default_epochs
                model = model.to(device)
                params = sum(q.numel() for q in model.parameters()) / 1e6
                print(f'\n=== {m} on {ds}: {epochs} epochs, {params:.3f}M params ===')
                t0 = time.time()
                train(model, train_loader, epochs, device)
                train_time = time.time() - t0
                acc, ms = evaluate(model, test_loader, device)
                print(f'  TEST ACC = {acc*100:.2f}%   train {train_time:.0f}s   infer {ms:.3f} ms/sample')
                w.writerow([ds, m, epochs, args.seed, f'{acc*100:.2f}', f'{params:.3f}',
                            f'{train_time:.1f}', f'{ms:.3f}', device.type])
                f.flush()
    print(f'\nSaved to {args.out}')


if __name__ == '__main__':
    main()

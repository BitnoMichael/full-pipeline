"""
Сверка масок двух запусков: Dice по каждой метке.

    python tools/compare.py эталон/ результат/ [teeth_only jaws_only combined_labels]
"""
import os
import sys

import nibabel as nib
import numpy as np
import torch


def confusion(a: np.ndarray, b: np.ndarray, device) -> np.ndarray:
    """Таблица 256x256: сколько вокселей имеют метку i в a и j в b."""
    table = torch.zeros(65536, dtype=torch.int64, device=device)
    a, b = a.reshape(-1), b.reshape(-1)
    for i in range(0, len(a), 1 << 26):
        pair = torch.from_numpy(a[i:i + (1 << 26)]).to(device).int() * 256 + \
            torch.from_numpy(b[i:i + (1 << 26)]).to(device).int()
        table += torch.bincount(pair, minlength=65536)
    return table.cpu().numpy().reshape(256, 256)


def dice(table: np.ndarray) -> dict:
    size_a, size_b = table.sum(1), table.sum(0)
    return {i: 2 * table[i, i] / (size_a[i] + size_b[i]) for i in range(1, 256) if size_a[i] + size_b[i]}


def summary(name: str, table: np.ndarray) -> str:
    d = dice(table)
    changed = table.sum() - np.trace(table)
    worst = sorted(d.items(), key=lambda kv: kv[1])[:6]
    return (f'{name}: средний Dice {np.mean(list(d.values())):.5f}, меток {len(d)}, другая метка у {changed} вокселей '
            f'({changed / max(1, table.sum() - table[0, 0]):.3%} от занятых); худшие: '
            + ', '.join(f'{k}={v:.4f}' for k, v in worst))


def load(path: str) -> np.ndarray:
    return np.asarray(nib.load(path).dataobj).astype(np.uint8).T.copy(order='C')


if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for name in sys.argv[3:] or ['teeth_only', 'jaws_only', 'combined_labels']:
        a, b = (load(os.path.join(folder, name + '.nii.gz')) for folder in sys.argv[1:3])
        if a.shape != b.shape:
            print(f'{name}: сетки разные, {a.shape[::-1]} и {b.shape[::-1]}, не сравниваю')
            continue
        print(summary(name, confusion(a, b, device)), flush=True)

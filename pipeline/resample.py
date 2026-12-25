"""
Пересчёт сетки на видеокарте.

nnU-Net перед сетью приводит снимок к шагу сети кубическим сплайном (skimage.resize, order=3) на процессоре. Сплайн
разделим по осям, а по каждой оси это линейное преобразование, то есть матрица (n_out, n_in). Матрицы строятся теми же
функциями, которыми считает сам nnU-Net (spline_filter1d и _axis_weights), включая обработку краёв, поэтому результат
отличается от исходного только округлением float32, а три умножения на матрицу занимают доли секунды.
"""
from functools import lru_cache
from typing import Sequence, Tuple

import numpy as np
import torch
from nnunetv2.preprocessing.resampling.spline_resampling import SCIPY_PREPAD, _apply_axis, _axis_weights
from scipy.ndimage import spline_filter1d


@lru_cache(maxsize=16)
def spline_matrix(n_in: int, n_out: int) -> np.ndarray:
    """Матрица кубического пересчёта одной оси: n_in отсчётов -> n_out."""
    if n_in == n_out:
        return np.eye(n_in, dtype=np.float32)
    basis = np.pad(np.eye(n_in, dtype=np.float64), ((SCIPY_PREPAD, SCIPY_PREPAD), (0, 0)), mode='edge')
    coefficients = spline_filter1d(basis, 3, axis=0, output=np.float64, mode='nearest')
    return _apply_axis(coefficients, 0, *_axis_weights(n_in, n_out)).astype(np.float32)


def resize_cubic(volume: torch.Tensor, shape: Sequence[int], prepare=None, slab: int = 64) -> torch.Tensor:
    """
    volume (x, y, z) -> shape. prepare(кусок) -> float32 вызывается на кусках вдоль последней оси до пересчёта
    (нормализация): так исходный снимок может оставаться в int16, а float32-копия целиком в памяти не появляется.
    Результат ограничен диапазоном входа, как в skimage.
    """
    shape = tuple(int(s) for s in shape)
    device = volume.device
    m = [torch.from_numpy(spline_matrix(i, o)).to(device) for i, o in zip(volume.shape, shape)]
    parts, low, high = [], None, None
    for z in range(0, volume.shape[2], slab):
        part = volume[:, :, z:z + slab]
        part = prepare(part) if prepare is not None else part.float()
        lo, hi = torch.aminmax(part)
        low = lo if low is None else torch.minimum(low, lo)
        high = hi if high is None else torch.maximum(high, hi)
        if shape[0] != volume.shape[0]:
            part = torch.tensordot(m[0], part, dims=([1], [0]))                              # (X, y, z)
        if shape[1] != volume.shape[1]:
            part = torch.matmul(m[1], part)                                                  # (X, Y, z)
        parts.append(part)
    out = torch.cat(parts, 2)
    del parts
    if shape[2] != volume.shape[2]:
        out = torch.matmul(out, m[2].T)                                                      # (X, Y, Z)
    if shape != tuple(volume.shape):
        out = torch.minimum(torch.maximum(out, low, out=out), high, out=out)
    return out


def nearest_indices(n_out: int, spacing_out: float, offset: float, n_in: int,
                    spacing_in: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Ближайший сосед вдоль одной оси, как sitk.Resample(..., sitkNearestNeighbor) при одинаковой ориентации сеток.
    offset: на сколько миллиметров начало выходной сетки дальше начала входной вдоль этой оси.
    Возвращает (индексы выхода, попавшие внутрь входа; соответствующие индексы входа).
    """
    index = np.floor((offset + np.arange(n_out) * spacing_out) / spacing_in + 0.5).astype(np.int64)
    inside = np.nonzero((index >= 0) & (index < n_in))[0]
    return inside, index[inside]

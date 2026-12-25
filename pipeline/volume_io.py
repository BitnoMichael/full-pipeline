"""
Чтение снимка и запись масок в NIfTI.

Уменьшенный снимок. Отправка по сети дольше всего расчёта, поэтому снимок можно прислать уже в сетке сети: диапазон сети,
кубический пересчёт как в resample.py, округление до целых HU. Это обычный .nii.gz, а заголовок исходного снимка лежит
в нём расширением NIfTI: после слова FULLGRID все 348 байт. По нему маски пишутся в исходной сетке.

Снимок КЛКТ весит сотни мегабайт в gzip, и обычная распаковка в один поток занимает заметную долю всего времени.
rapidgzip распаковывает обычный .gz всеми ядрами, isal быстро сжимает. Если их нет, работает стандартный gzip.
"""
import gzip
import io
import os
import shutil
import tempfile
from dataclasses import dataclass
from typing import Optional, Tuple

import nibabel as nib
import numpy as np



def cpu_quota() -> int:
    """Сколько ядер отдано контейнеру: os.cpu_count() показывает все ядра машины (48 вместо 12 на a10g-large)."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        with open('/sys/fs/cgroup/cpu.max') as f:
            quota, period = f.read().split()
        available = min(available, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return available


THREADS = cpu_quota()
FULL_GRID = b'FULLGRID'                   # метка расширения NIfTI с заголовком исходного снимка


@dataclass
class Volume:
    path: str
    raw: np.ndarray                  # (z, y, x) как в файле; истинное значение = raw * slope + intercept
    slope: float
    intercept: float
    header: nib.Nifti1Header         # у уменьшенного снимка - заголовок исходного: в этой сетке пишутся маски
    affine: np.ndarray               # RAS, как в nibabel
    full_shape: Optional[Tuple[int, ...]] = None     # (x, y, z) исходного снимка, если прислан уменьшенный


@dataclass
class Geometry:
    """Геометрия в системе ITK (LPS), порядок осей x, y, z."""
    spacing: Tuple[float, ...]
    origin: Tuple[float, ...]
    direction: Tuple[float, ...]

    def crop(self, start_xyz) -> 'Geometry':
        shift = np.array(self.direction).reshape(3, 3) @ (np.array(start_xyz, float) * np.array(self.spacing))
        return Geometry(self.spacing, _f32(np.array(self.origin) + shift), self.direction)

    def oriented(self, orientation, shape_xyz) -> 'Geometry':
        """Геометрия массива размером shape_xyz после orientation.apply: те же воксели на тех же местах в пациенте."""
        if orientation.axis == [0, 1, 2] and not any(orientation.reverse):
            return self
        direction = np.array(self.direction).reshape(3, 3)
        first = np.zeros(3)                                      # старый индекс вокселя, который станет нулевым
        for axis, reverse in zip(orientation.axis, orientation.reverse):
            first[axis] = shape_xyz[axis] - 1 if reverse else 0
        origin = np.array(self.origin) + direction @ (first * np.array(self.spacing))
        columns = direction[:, orientation.axis] * np.where(orientation.reverse, -1., 1.) + 0.
        return Geometry(tuple(self.spacing[a] for a in orientation.axis), _f32(origin),
                        tuple(float(v) for v in columns.ravel()))

    def apply_to(self, image):
        image.SetSpacing(self.spacing)
        image.SetOrigin(self.origin)
        image.SetDirection(self.direction)
        return image


def _f32(values) -> Tuple[float, ...]:
    """NIfTI хранит геометрию в float32: приводим к тем же числам, что получились бы после записи и чтения файла."""
    return tuple(float(np.float32(v)) for v in values)


def _read_bytes(path: str) -> memoryview:
    if not path.endswith('.gz'):
        with open(path, 'rb') as f:
            return memoryview(f.read())
    try:
        import rapidgzip
        with rapidgzip.open(path, parallelization=THREADS) as f:
            return memoryview(f.read())
    except ImportError:
        pass
    try:
        from isal import igzip as gz
    except ImportError:
        gz = gzip
    with gz.open(path, 'rb') as f:
        return memoryview(f.read())


def _full_header(start) -> Optional[nib.Nifti1Header]:
    """Заголовок исходного снимка из уменьшенного; None у обычного файла. start: начало распакованного файла."""
    start = bytes(start[:716])
    if len(start) < 716 or start[348] != 1 or start[360:368] != FULL_GRID:
        return None
    return nib.Nifti1Header(start[368:])


def read_volume(path: str) -> Volume:
    data = _read_bytes(path)
    header = nib.Nifti1Header(bytes(data[:348]))
    shape = header.get_data_shape()
    if len(shape) == 4 and shape[3] == 1:
        shape = shape[:3]
    if len(shape) != 3:
        raise ValueError(f'{path}: ожидался трёхмерный снимок, а в файле {shape}')
    dtype = header.get_data_dtype()
    raw = np.frombuffer(data, dtype, count=int(np.prod(shape)), offset=int(header['vox_offset'])).reshape(shape[::-1])
    if not dtype.isnative:
        raw = raw.astype(dtype.newbyteorder('='))
    if raw.dtype not in (np.int16, np.uint8, np.int8, np.int32, np.float32):
        raw = raw.astype(np.int32 if raw.dtype == np.uint16 else np.float32)
    slope, intercept = header.get_slope_inter()
    full = _full_header(data)
    return Volume(path, raw, 1. if slope is None else float(slope), 0. if intercept is None else float(intercept),
                  header if full is None else full, (header if full is None else full).get_best_affine(),
                  None if full is None else tuple(full.get_data_shape()))


def read_geometry(path: str) -> Geometry:
    """Геометрия исходного снимка глазами SimpleITK (читается только заголовок файла)."""
    if path.endswith('.gz'):
        with gzip.open(path, 'rb') as f:
            full = _full_header(f.read(716))
        if full is not None:
            lps = np.diag([-1., -1., 1.]) @ full.get_best_affine()[:3]
            spacing = tuple(float(s) for s in full.get_zooms()[:3])
            return Geometry(spacing, tuple(lps[:, 3]), tuple((lps[:, :3] / spacing).ravel()))
    import SimpleITK as sitk
    reader = sitk.ImageFileReader()
    reader.SetFileName(path)
    reader.ReadImageInformation()
    return Geometry(tuple(reader.GetSpacing()[:3]), tuple(reader.GetOrigin()[:3]), _direction3(reader))


def _direction3(reader) -> Tuple[float, ...]:
    d = reader.GetDirection()
    n = int(round(len(d) ** 0.5))
    return tuple(d[r * n + c] for r in range(3) for c in range(3))


def publish(temporary: str, path: str):
    """Готовый файл целиком: в папке результатов (это сетевой диск) не должно оказаться недописанного."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    shutil.copyfile(temporary, path)
    os.remove(temporary)


def write_mask(mask: np.ndarray, like: Volume, path: str):
    """Маска uint8 (z, y, x) в сетке снимка like."""
    header = like.header.copy()
    header.set_data_dtype(np.uint8)
    header.set_data_shape(mask.shape[::-1])
    header.set_slope_inter(1, 0)
    header['cal_min'] = header['cal_max'] = 0
    header['descrip'] = b'full-pipeline'
    header['vox_offset'] = 352
    header['magic'] = b'n+1'
    with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as t:
        temporary = t.name
    with _gzip_writer(temporary) as f:
        f.write(header.binaryblock)
        f.write(b'\0' * (352 - len(header.binaryblock)))
        flat = memoryview(np.ascontiguousarray(mask)).cast('B')
        for start in range(0, len(flat), 1 << 24):
            f.write(flat[start:start + (1 << 24)])
    publish(temporary, path)


def write_mask_with_geometry(mask: np.ndarray, geometry: Geometry, path: str):
    """Маска uint8 (z, y, x) в произвольной сетке (небольшая, пишет SimpleITK)."""
    import SimpleITK as sitk
    with tempfile.NamedTemporaryFile(suffix='.nii.gz', delete=False) as t:
        temporary = t.name
    sitk.WriteImage(geometry.apply_to(sitk.GetImageFromArray(mask)), temporary, True)
    publish(temporary, path)


def _gzip_writer(path: str):
    try:
        from isal import igzip_threaded
        return igzip_threaded.open(path, 'wb', compresslevel=2, threads=max(1, min(THREADS - 1, 8)))
    except ImportError:
        return gzip.open(path, 'wb', compresslevel=1)

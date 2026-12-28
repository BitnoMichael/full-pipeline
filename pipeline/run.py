"""
КЛКТ -> маски зубов (FDI), челюстей и нижнечелюстного канала. Один процесс, все этапы в памяти видеокарты.

Профили exact и fast:

  снимок ─┬─ DentalSegmentator (nnU-Net) ───────────────────────────────┬─ jaws_only.nii.gz
          │                                                             ├─ combined_labels.nii.gz
          └─ обрезка → 0.3 мм → TIPs 803 (зубы) → TIPs 812 (номера) ────┴─ teeth_only.nii.gz

Профиль universal (по умолчанию): все три маски даёт одна сеть UniversalLabDentalSegmentator.

Метки combined_labels: 11..48 зубы по FDI, 51 верхняя челюсть (и череп), 52 нижняя челюсть, 55 канал,
151..185 молочные зубы (FDI + 100, только universal).
"""
import argparse
import gc
import glob
import json
import os
import sys
import tempfile
import time
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import volume_io
from .volume_io import Geometry, Volume

# обрезка снимка для TIPs, см. crop_box
TARGET, PAD_KEEP, PAD_CUT = 450, 40, 5
TIPS_SPACING = 0.3
JAW_LABELS = {1: 51, 2: 52, 5: 55}

# mirror: каждая плитка считается ещё и в 7 отражениях, ответы усредняются (как в исходном пайплайне), в 8 раз дольше.
# step: сдвиг окна в долях плитки для сетей dental, teeth, numbers
# Отражения для universal вредны: сеть различает стороны по направлению осей, усреднение их смешивает.
PROFILES = {
    'exact': {'mirror': True, 'step': {'dental': 0.5, 'teeth': 0.5, 'numbers': 0.8}},
    'fast': {'mirror': False, 'step': {'dental': 0.5, 'teeth': 0.5, 'numbers': 0.5}},
    'universal': {'mirror': False, 'step': {'universal': 0.5}},
}
MIRROR_BATCH = 4                                                    # отражений в одном проходе сети

warnings.filterwarnings('ignore', message='The given NumPy array is not writable')
warnings.filterwarnings('ignore', message='Detected old nnU-Net plans format')

# как были записаны снимки, на которых учили сети (см. orientation.py). TIPs считает правой сторону, к которой растёт x
TIPS_AXES = ('R', 'A', 'S')
# к этой записи приводится весь снимок, чтобы ответ не зависел от файла: так пишет dcm2niix
SCAN_AXES = ('L', 'A', 'S')
UNIVERSAL_AXES = ('L', 'P', 'S')

TIPS_MODEL = 'nnUNetTrainerUMambaBot__nnUNetPlans__3d_fullres'
DENTAL_MODEL = 'nnUNetTrainer__nnUNetPlans__3d_fullres'


class Clock:
    def __init__(self):
        self.start = self.last = time.perf_counter()
        self.stages = []

    def __call__(self, name: str):
        now = time.perf_counter()
        self.stages.append((name, now - self.last))
        print(f'[{now - self.start:7.2f} с] {name}: {now - self.last:.2f} с', flush=True)
        self.last = now


# ------------------------------------------------------------------------------------------------ шаги пайплайна ----
def percentile(raw, q: float) -> float:
    """np.percentile (линейная интерполяция) по всему объёму; целые снимки считаются гистограммой на видеокарте."""
    import torch
    if raw.dtype.is_floating_point:
        return float(np.percentile(raw.cpu().numpy(), q))
    low = int(raw.min())
    counts = None
    for part in raw.split(32):
        c = torch.bincount((part.reshape(-1).int() - low), minlength=int(raw.max()) - low + 1)
        counts = c if counts is None else counts + c
    cumulative = counts.cumsum(0).cpu().numpy()
    position = q / 100 * (raw.numel() - 1)
    k = int(np.floor(position))
    below, above = (int(np.searchsorted(cumulative, i, side='right')) + low
                    for i in (k, min(k + 1, raw.numel() - 1)))
    return below + (above - below) * (position - k)


def crop_box(raw, axcodes):
    """
    Область снимка для TIPs: рамка вокруг костной ткани (выше 85-го перцентиля) с полями, по каждой оси не больше
    450 вокселей; лишнее отрезается сзади и сверху. raw: (z, y, x) на видеокарте. Возвращает start, end в порядке x, y, z.
    """
    import torch
    threshold = percentile(raw, 85)
    shape = np.array(raw.shape[::-1])
    mask = raw > threshold
    plane = mask.any(0)                                          # (y, x)
    lines = [plane.any(0), plane.any(1), mask.any(2).any(1)]     # x, y, z
    index = [torch.nonzero(line)[:, 0] for line in lines]
    if any(len(i) == 0 for i in index):
        raise ValueError('на снимке не нашлось костной ткани')
    min_c = np.array([int(i[0]) for i in index])
    max_c = np.array([int(i[-1]) for i in index])

    start = np.maximum(min_c - PAD_KEEP, 0)
    end = np.minimum(max_c + 1 + PAD_KEEP, shape)
    for axis, code in enumerate(axcodes):
        if code in ('P', 'S'):
            end[axis] = min(end[axis], max_c[axis] + PAD_CUT)
        elif code in ('A', 'I'):
            start[axis] = max(start[axis], min_c[axis] - PAD_CUT)
    for axis, code in enumerate(axcodes):
        excess = end[axis] - start[axis] - TARGET
        if excess <= 0:
            continue
        if code in ('P', 'S'):
            end[axis] -= excess
        elif code in ('A', 'I'):
            start[axis] += excess
        else:
            start[axis] += excess // 2
            end[axis] -= excess - excess // 2
    for axis, code in enumerate(axcodes):
        deficit = TARGET - (end[axis] - start[axis])
        if deficit <= 0:
            continue
        if code in ('P', 'S'):
            end[axis] = min(end[axis] + deficit, shape[axis])
        elif code in ('L', 'R'):
            start[axis] = max(start[axis] - deficit // 2, 0)
            end[axis] = min(end[axis] + (deficit - deficit // 2), shape[axis])
    return start, end


def tips_input(part: np.ndarray, slope: float, intercept: float, geometry: Geometry):
    """Обрезанный снимок с шагом 0.3 мм, int16 (z, y, x), и его геометрия."""
    import SimpleITK as sitk
    part = (part.astype(np.float32) * np.float32(slope) + np.float32(intercept)).astype(np.int16)
    image = geometry.apply_to(sitk.GetImageFromArray(part))
    size = [int(round(n * (s / TIPS_SPACING))) for n, s in zip(image.GetSize(), image.GetSpacing())]
    out = sitk.Resample(image, size, sitk.Transform(), sitk.sitkLinear, image.GetOrigin(), [TIPS_SPACING] * 3,
                        image.GetDirection(), 0, image.GetPixelID())
    spacing = volume_io._f32(out.GetSpacing())
    return sitk.GetArrayFromImage(out), Geometry(spacing, tuple(out.GetOrigin()), tuple(out.GetDirection()))


def offset_map(teeth):
    """Второй канал сети 812: расстояние вокселя зуба до средней плоскости зубного ряда по оси x (в вокселях)."""
    import torch
    mask = teeth > 0
    x = torch.arange(teeth.shape[2], device=teeth.device, dtype=torch.float64)
    counts = mask.sum((0, 1), dtype=torch.float64)
    if float(counts.sum()) == 0:
        raise ValueError('TIPs не нашла на снимке ни одного зуба')
    centre = (counts * x).sum() / counts.sum()
    return mask * (x - centre).float()


def translate(labels, table):
    """Замена меток по таблице, кусками: индексы int32 на весь снимок заняли бы 3 ГБ."""
    import torch
    return torch.cat([table[part.int()] for part in labels.split(64)])


def to_fdi(labels):
    """Номера классов сети 812 -> FDI: 1..8 -> 21..28, 21..28 -> 41..48, остальные совпадают."""
    import torch
    table = torch.arange(256, dtype=torch.uint8, device=labels.device)
    table[21:29] += 20
    table[1:9] += 20
    return translate(labels, table)


def universal_table(device):
    """Классы UniversalLab -> метки combined_labels."""
    import torch
    table = torch.zeros(256, dtype=torch.uint8, device=device)
    adult = [q * 10 + k for q, ks in ((1, range(8, 0, -1)), (2, range(1, 9)), (3, range(8, 0, -1)), (4, range(1, 9)))
             for k in ks]
    baby = [100 + q * 10 + k for q, ks in ((5, range(5, 0, -1)), (6, range(1, 6)), (7, range(5, 0, -1)),
                                           (8, range(1, 6))) for k in ks]
    table[1:56] = torch.tensor(adult + baby + [52, 51, 55], dtype=torch.uint8, device=device)
    return table


def check_sizes(labels, spacing, limit: float = 4000.):
    """Зуб не бывает больше limit мм3: значит, сеть приняла за него кость. Возвращает список предупреждений."""
    import torch
    counts = sum(torch.bincount(part.reshape(-1).int(), minlength=256) for part in labels.split(32))
    volumes = (counts.double() * float(np.prod(spacing))).cpu().numpy()
    problems = [f'зуб {label if label <= 48 else label - 100}: {volumes[label] / 1000:.1f} см3, сеть приняла за него кость'
                for label in (*range(11, 49), *range(151, 186)) if volumes[label] > limit]
    for problem in problems:
        print(f'!!! {problem}', flush=True)
    return problems


def check_sides(labels, axcodes):
    """
    Правые зубы (1x, 4x) должны лежать справа от левых (2x, 3x). Иначе неверна ориентация в файле или ошиблась сеть.
    Возвращает список предупреждений.
    """
    import torch
    problems = []
    across = next(i for i, code in enumerate(axcodes) if code in 'LR')
    dim = 2 - across
    others = [d for d in range(3) if d != dim]
    position = torch.arange(labels.shape[dim], device=labels.device, dtype=torch.float64)
    for right, left, jaw in ((1, 2, 'верх'), (4, 3, 'низ')):
        centre = []
        for quadrant in (right, left):
            mask = (labels >= quadrant * 10 + 1) & (labels <= quadrant * 10 + 8)
            counts = mask.sum(others, dtype=torch.float64)
            centre.append(float((counts * position).sum() / counts.sum()) if float(counts.sum()) else None)
        if None in centre:
            continue
        if (centre[0] > centre[1]) != (axcodes[across] == 'R'):
            problems.append(f'{jaw}: правые и левые зубы стоят не на своих сторонах, проверьте ориентацию снимка')
            print(f'!!! {problems[-1]}', flush=True)
    return problems


def merge(jaws, teeth, full: Geometry, part: Geometry):
    """Челюсти в сетке снимка, поверх них зубы (ближайший сосед из сетки 0.3 мм)."""
    import torch
    from .resample import nearest_indices
    combined = torch.zeros_like(jaws)
    for source, label in JAW_LABELS.items():
        combined.masked_fill_(jaws == source, label)
    rotation = np.array(full.direction).reshape(3, 3)
    offset = rotation.T @ (np.array(full.origin) - np.array(part.origin))
    where, index = zip(*[nearest_indices(jaws.shape[2 - a], full.spacing[a], offset[a], teeth.shape[2 - a],
                                         part.spacing[a]) for a in range(3)])
    if any(len(w) == 0 for w in where):
        return combined
    ix, iy, iz = [torch.from_numpy(i).to(jaws.device) for i in index]
    sampled = teeth[iz][:, iy][:, :, ix]
    region = combined[where[2][0]:where[2][-1] + 1, where[1][0]:where[1][-1] + 1, where[0][0]:where[0][-1] + 1]
    region.copy_(torch.where(sampled > 0, sampled, region))
    return combined


# ------------------------------------------------------------------------------------------------------- запуск ----
def model_dir(root: str, pattern: str, model: str) -> str:
    found = sorted(glob.glob(os.path.join(root, pattern, model)))
    if not found:
        raise FileNotFoundError(f'нет модели {os.path.join(root, pattern, model)}: подключите бакет с весами '
                                f'или выберите другой профиль (PROFILE)')
    return found[0]


def load_models(pool: ThreadPoolExecutor, roots: dict, profile: dict, device, compiled=()):
    """Загрузка сетей профиля параллельно с чтением снимка. compiled: какие компилировать. Возвращает {имя: Future}."""
    from .predictor import Predictor, ToothLimit
    limits = {'universal': ToothLimit(teeth=(1, 52), bones=(53, 54, 55))}            # классы см. universal_table

    def load(key, title, *args):
        return Predictor(title, device, profile['step'][key], profile['mirror'], MIRROR_BATCH, key in compiled,
                         limits.get(key)).load(*args)

    checkpoints = ['checkpoint_best.pth', 'checkpoint_final.pth']
    networks = {
        'dental': ('DentalSegmentator', 'dental', '', DENTAL_MODEL, '0'),
        'teeth': ('TIPs 803', 'tips', 'Dataset803*', TIPS_MODEL, 'all'),
        'numbers': ('TIPs 812', 'tips', 'Dataset812*', TIPS_MODEL, 'all'),
        'universal': ('UniversalLab', 'universal', '', '', '0'),
    }
    return {key: pool.submit(load, key, title, model_dir(roots[root], pattern, model), fold, checkpoints)
            for key, (title, root, pattern, model, fold) in networks.items() if key in profile['step']}


def process(volume: Volume, geometry: Geometry, models: dict, output: str, device, clock: Clock,
            writers: ThreadPoolExecutor) -> dict:
    """Один снимок. models: {имя: Future с Predictor}. Возвращает маски (на видеокарте) и список предупреждений."""
    import nibabel as nib
    import torch
    from .orientation import Orientation
    axcodes = nib.aff2axcodes(volume.affine)
    if 'universal' in models:
        return process_universal(volume, geometry, axcodes, models, output, device, clock, writers)
    if volume.full_shape is not None:
        raise ValueError('уменьшенный снимок понимает только профиль universal: у других сетей своя сетка')
    pending = []
    scan, back = Orientation(axcodes, SCAN_AXES), Orientation(SCAN_AXES, axcodes)
    tips = Orientation(SCAN_AXES, TIPS_AXES)
    full = geometry.oriented(scan, volume.raw.shape[::-1])
    with torch.inference_mode():
        raw = scan.apply(torch.from_numpy(volume.raw).to(device)).contiguous()
        start, end = crop_box(raw, SCAN_AXES)
        clock(f'снимок {volume.raw.shape[::-1]} на видеокарте, область TIPs {start} → {end}')
        area = raw[start[2]:end[2], start[1]:end[1], start[0]:end[0]].cpu().numpy()
        small = writers.submit(tips_input, area, volume.slope, volume.intercept, full.crop(start))    # на процессоре

        jaws = models['dental'].result().segment([raw], full.spacing[::-1], volume.slope, volume.intercept)
        del raw
        clock('DentalSegmentator: челюсти')
        jaws_host = back.apply(jaws).cpu().numpy()
        pending.append(writers.submit(volume_io.write_mask, jaws_host, volume, os.path.join(output, 'jaws_only.nii.gz')))

        ct, part = small.result()
        ct, spacing = tips.apply(torch.from_numpy(ct).to(device)), tips.spacing(part.spacing)
        teeth = models['teeth'].result().segment([ct], spacing)
        clock(f'TIPs 803: зубы, сетка {tuple(ct.shape[::-1])}')
        teeth = tips.undo(to_fdi(models['numbers'].result().segment([ct, offset_map(teeth)], spacing)))
        problems = check_sides(teeth, SCAN_AXES)
        clock('TIPs 812: номера зубов')

        combined = back.apply(merge(jaws, teeth, full, part))
        part = part.oriented(back, tuple(teeth.shape[::-1]))
        jaws, teeth = back.apply(jaws), back.apply(teeth)
        pending.append(writers.submit(volume_io.write_mask_with_geometry, teeth.cpu().numpy(), part,
                                      os.path.join(output, 'teeth_only.nii.gz')))
        pending.append(writers.submit(volume_io.write_mask, combined.cpu().numpy(), volume,
                                      os.path.join(output, 'combined_labels.nii.gz')))
        clock('объединение')
        for p in pending:
            p.result()
        clock('запись')
    return {'combined': combined, 'jaws': jaws, 'teeth': teeth, 'warnings': problems}


def process_universal(volume: Volume, geometry: Geometry, axcodes, models: dict, output: str, device, clock: Clock,
                      writers: ThreadPoolExecutor) -> dict:
    """То же одной сетью: зубы, челюсти и канал за один проход. Все маски в сетке снимка."""
    import torch
    from .orientation import Orientation
    from .teeth import unite_split_teeth
    network = Orientation(axcodes, UNIVERSAL_AXES)
    with torch.inference_mode():
        raw = network.apply(torch.from_numpy(volume.raw).to(device)).contiguous()
        full_shape = volume.full_shape and network.shape(volume.full_shape)
        predictor = models['universal'].result()
        labels = predictor.segment([raw], network.spacing(geometry.spacing), volume.slope, volume.intercept, full_shape)
        del raw
        if predictor.collapsed:
            print(f'Сеть сорвалась в {predictor.collapsed} окнах из {predictor.windows}: приняла кость за зуб. Зубы там '
                  f'названы по соседним окнам', flush=True)
        combined = network.undo(translate(labels, universal_table(device)))
        del labels
        problems = unite_split_teeth(combined, geometry.spacing[::-1])
        problems += check_sides(combined, axcodes) + check_sizes(combined, geometry.spacing)
        clock('UniversalLab: зубы, челюсти и канал')
        teeth = torch.where(((combined >= 11) & (combined <= 48)) | (combined > 100), combined, 0)
        jaws = torch.zeros_like(combined)                                 # те же номера, что у DentalSegmentator
        for source, label in JAW_LABELS.items():
            jaws.masked_fill_(combined == label, source)
        for low, high, label in ((11, 28, 3), (31, 48, 4), (151, 165, 3), (171, 185, 4)):
            jaws.masked_fill_((combined >= low) & (combined <= high), label)
        masks = {'combined_labels': combined, 'jaws_only': jaws, 'teeth_only': teeth}
        for p in [writers.submit(volume_io.write_mask, mask.cpu().numpy(), volume,
                                 os.path.join(output, name + '.nii.gz')) for name, mask in masks.items()]:
            p.result()
        clock('запись')
    return {'combined': combined, 'jaws': jaws, 'teeth': teeth, 'warnings': problems}


def report(combined) -> dict:
    """Печатает, что нашлось на снимке. Возвращает {метка: число вокселей}."""
    import torch
    counts = torch.bincount(combined.reshape(-1).int(), minlength=56).cpu().numpy() if combined.numel() < 2 ** 31 \
        else np.bincount(combined.cpu().numpy().ravel(), minlength=56)
    names = {0: 'фон', 51: 'верхняя челюсть', 52: 'нижняя челюсть', 55: 'канал'}
    for label, count in enumerate(counts):
        if count:
            print(f'  {label:>3} {names.get(label, f"зуб {label}" if label <= 48 else f"молочный зуб {label - 100}")}: {count}')
    return {label: int(count) for label, count in enumerate(counts) if count}


def find_input(folder: str) -> str:
    files = sorted(glob.glob(os.path.join(folder, '*.nii.gz'))) or sorted(glob.glob(os.path.join(folder, '*.nii')))
    if not files:
        raise FileNotFoundError(f'в {folder} нет файлов .nii.gz')
    return files[0]


# ------------------------------------------------------------------------------------------------ много снимков ----
def read(folder: str):
    path = find_input(folder)
    return volume_io.read_volume(path), volume_io.read_geometry(path)


def write_status(folder: str, status: dict):
    """status.json появляется последним: если он есть, все файлы снимка уже на месте."""
    with tempfile.NamedTemporaryFile('w', suffix='.json', delete=False, encoding='utf-8') as t:
        json.dump(status, t, ensure_ascii=False)
    volume_io.publish(t.name, os.path.join(folder, 'status.json'))


def run_batch(cases: list, args, models: dict, device, clock: Clock, pool: ThreadPoolExecutor,
              writers: ThreadPoolExecutor) -> int:
    """
    Много снимков одной задачей: INPUT/имя/*.nii.gz -> OUTPUT/имя/. Сеть загружена один раз, следующий снимок читается,
    пока считается текущий. Ошибка в одном снимке записывается в его status.json и не мешает остальным.
    """
    import torch
    failed = 0
    ahead = pool.submit(read, os.path.join(args.input, cases[0]))
    for i, case in enumerate(cases):
        current, started, output = ahead, time.perf_counter(), os.path.join(args.output, case)
        ahead = pool.submit(read, os.path.join(args.input, cases[i + 1])) if i + 1 < len(cases) else None
        print(f'--- снимок {i + 1} из {len(cases)}: {case}', flush=True)
        try:
            volume, geometry = current.result()
            clock('ожидание чтения снимка')
            result = process(volume, geometry, models, output, device, clock, writers)
            labels = report(result['combined'])
            # размеры - чтобы получатель отличил дошедшие файлы от тех, что сетевой диск ещё дописывает
            files = {name: os.path.getsize(os.path.join(output, name)) for name in sorted(os.listdir(output))
                     if name.endswith('.nii.gz')}
            status = {'ok': True, 'warnings': result['warnings'], 'labels': labels, 'files': files}
        except Exception as error:                          # noqa: BLE001 - остальные снимки должны досчитаться
            traceback.print_exc()
            failed += 1
            status = {'ok': False, 'error': f'{type(error).__name__}: {error}'}
        volume = geometry = current = result = None         # память видеокарты и машины - следующему снимку
        if not status['ok']:
            gc.collect()                                    # трассировка ошибки могла удержать тензоры
            if device.type == 'cuda':
                torch.cuda.empty_cache()
        write_status(output, {**status, 'seconds': round(time.perf_counter() - started, 1)})
    print(f'Готово снимков: {len(cases) - failed} из {len(cases)}', flush=True)
    return 1 if failed == len(cases) else 0


def main(argv=None) -> int:
    env = os.environ.get
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', default=env('INPUT_DIR', '/input'))
    parser.add_argument('--models-tips', default=env('MODELS_TIPS', '/models-tips'))
    parser.add_argument('--models-dental', default=env('MODELS_DENTAL', '/models-dental'))
    parser.add_argument('--models-universal', default=env('MODELS_UNIVERSAL', '/models-universal'))
    parser.add_argument('--output', default=env('OUTPUT_DIR', '/output'))
    parser.add_argument('--cache', default=env('CACHE_DIR', '/cache'),
                        help='папка для кэша компиляции между запусками, необязательная')
    parser.add_argument('--profile', choices=sorted(PROFILES), default=env('PROFILE') or 'universal',
                        help='по умолчанию universal')
    parser.add_argument('--cases', default=env('CASES', ''),
                        help='имена папок внутри INPUT через запятую: каждый снимок в своей папке, ответ в OUTPUT/имя')
    args = parser.parse_args(argv)
    cases = [case.strip() for case in args.cases.split(',') if case.strip()]

    clock = Clock()
    path = None if cases else find_input(args.input)
    print(f'Снимков: {len(cases)}, профиль: {args.profile}' if cases else f'Снимок: {path}, профиль: {args.profile}',
          flush=True)
    with ThreadPoolExecutor(4) as pool, ThreadPoolExecutor(3) as writers:
        # чтение начинается раньше импорта torch: распаковка идёт вне GIL
        if not cases:
            volume, geometry = pool.submit(volume_io.read_volume, path), pool.submit(volume_io.read_geometry, path)
        import torch
        from . import compile_cache
        torch.set_num_threads(volume_io.THREADS)
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cpu':
            print('!!! Видеокарта не найдена, расчёт на процессоре займёт часы', flush=True)
        # Компиляция окупается только с отражениями, когда проходов тысячи. Без кэша - лишь у самой большой сети
        compiled, cached, caching = (), False, False
        if device.type == 'cuda' and PROFILES[args.profile]['mirror'] and compile_cache.available():
            caching = compile_cache.usable(args.cache)
            cached = caching and compile_cache.load(args.cache, args.profile)
            compiled = ('dental', 'teeth', 'numbers') if caching else ('dental',)
            print(f'Компиляция сетей: {", ".join(compiled)}; кэш: '
                  f'{"найден" if cached else "пока пуст" if caching else "не подключён"}', flush=True)
        roots = {'tips': args.models_tips, 'dental': args.models_dental, 'universal': args.models_universal}
        models = load_models(pool, roots, PROFILES[args.profile], device, compiled)
        if not cases:
            volume, geometry = volume.result(), geometry.result()
        for model in models.values():
            model.result()                                  # нет весов или файл испорчен: лучше узнать до расчёта
        clock('запуск, чтение весов' if cases else 'запуск, чтение снимка и весов')
        if cases:
            code = run_batch(cases, args, models, device, clock, pool, writers)
        else:
            result = process(volume, geometry, models, args.output, device, clock, writers)
        if caching and not cached:
            compile_cache.save(args.cache, args.profile)
            clock('сохранение кэша компиляции')
    if cases:
        return code
    report(result['combined'])
    print(f'Готово за {time.perf_counter() - clock.start:.1f} с', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

"""
Один зуб - один номер.

Сеть выбирает номер отдельно для каждого вокселя. Если у пациента не хватает зуба, она не может решить, какой по счёту
следующий: соседние окна называют один и тот же зуб по-разному (14 и 15), и он выходит пёстрым. Что это зуб, сеть при
этом знает твёрдо, поэтому границы верны и поправить нужно только номера.

Куски одного зуба узнаются по касанию: разрез внутри зуба занимает заметную долю поверхности меньшего куска, а соседние
зубы касаются лишь краями коронок. На снимках пяти пациентов у соседей эта доля не больше 0.07, у кусков от 0.19 до 0.78.

Соседние зубы, названные одним номером, срастаются краями коронок в один кусок на тонком перешейке. Такой кусок режется
по перешейку, чтобы зубы не забрали номер друг у друга.
"""
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import ndimage

FRAGMENT_CONTACT = 0.1            # доля поверхности, с которой обломок присоединяется к зубу
TOOTH_CONTACT = 0.2               # то же для двух кусков, каждый из которых может быть целым зубом: ошибка здесь дороже
TOOTH_VOLUME = 100.               # мм3. Меньший кусок, чей номер есть у другого зуба, - обломок; меньше этого - не два зуба
DOUBT = 0.1                       # доля объёма зуба под другим номером, с которой о номере нужно предупредить
NECK_MM = 1.0                     # половина толщины перешейка (мм): кусок, который держится перешейком тоньше 2 * NECK_MM, режется


class _Part:
    """Кусок зуба или уже собранный зуб."""

    def __init__(self, piece: int, number: int, volume: float, surface: float, whole: bool, main: bool):
        self.pieces = [piece]
        self.volumes = {number: volume}                         # номер -> объём, мм3
        self.main = {number} if main else set()                 # номера, самый большой кусок которых здесь
        self.surface = surface
        self.whole = whole                                      # может быть целым зубом, а не обломком
        self.contacts: Dict['_Part', float] = {}                # сосед -> площадь касания, мм2

    @property
    def volume(self) -> float:
        return sum(self.volumes.values())

    @property
    def number(self) -> int:
        """Номер, под которым больше объёма. Номер, чей главный кусок у другого зуба, уступает: иначе вышло бы два 15."""
        return max(self.volumes, key=lambda n: (n in self.main, self.volumes[n], -n))

    def absorb(self, other: '_Part'):
        self.surface += other.surface - 2 * self.contacts.pop(other)
        self.pieces += other.pieces
        self.main |= other.main
        self.whole |= other.whole
        for number, volume in other.volumes.items():
            self.volumes[number] = self.volumes.get(number, 0.) + volume
        del other.contacts[self]
        for neighbour, area in other.contacts.items():
            del neighbour.contacts[other]
            self.contacts[neighbour] = neighbour.contacts[self] = self.contacts.get(neighbour, 0.) + area


def unite_split_teeth(labels: torch.Tensor, spacing: Sequence[float]) -> List[str]:
    """
    Исправляет номера в labels (метки combined_labels, uint8) на месте. spacing - шаг сетки в порядке измерений labels.
    Возвращает предупреждения о зубах, номер которых стоит проверить глазами.
    """
    window = _teeth_window(labels)
    if window is None:
        return []
    pieces, numbers = _split_into_pieces(labels[window].cpu().numpy(), spacing)
    parts = _measure(torch.from_numpy(pieces).to(labels.device), numbers, spacing)
    warnings = _unite(parts)

    renamed = numbers.copy()
    for part in parts:
        renamed[part.pieces] = part.number
    if (renamed != numbers).any():
        table = torch.from_numpy(renamed.astype(np.uint8)).to(labels.device)
        area = labels[window]                                   # вид на labels, а не копия
        for layer, layer_pieces in zip(area, pieces):           # слоями: индексы занимают впятеро больше самих меток
            index = torch.from_numpy(layer_pieces).to(labels.device)
            layer.copy_(torch.where(index > 0, table[index], layer))
        united = sorted(_fdi(p.number) for p in parts if p.volume - p.volumes[p.number] >= 1.)      # крошки не в счёт
        if united:
            print(f'Собраны из кусков с разными номерами зубы: {", ".join(map(str, united))}', flush=True)
    return warnings


def _is_tooth(labels):
    return ((labels >= 11) & (labels <= 48)) | (labels > 100)


def _teeth_window(labels: torch.Tensor):
    """Область зубов: обычно это несколько процентов снимка."""
    lines = [torch.zeros(size, dtype=torch.bool, device=labels.device) for size in labels.shape]
    for start in range(0, labels.shape[0], 64):
        teeth = _is_tooth(labels[start:start + 64])
        lines[0][start:start + 64] = teeth.any(2).any(1)
        lines[1] |= teeth.any(2).any(0)
        lines[2] |= teeth.any(1).any(0)
    if not bool(lines[0].any()):
        return None
    index = [torch.nonzero(line)[:, 0] for line in lines]
    return tuple(slice(int(i[0]), int(i[-1]) + 1) for i in index)


def _split_into_pieces(labels: np.ndarray, spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Связные куски одного номера: массив с порядковым номером куска (0 - не зуб) и метка каждого куска."""
    teeth = np.where(_is_tooth(labels), labels, 0)
    pieces, numbers = np.zeros(labels.shape, np.int32), [0]
    for number, box in enumerate(ndimage.find_objects(teeth), 1):
        if box is None:
            continue
        found, count = ndimage.label(teeth[box] == number)
        np.add(found, len(numbers) - 1, out=pieces[box], where=found > 0)
        numbers += [number] * count
    return _cut_necks(pieces, np.array(numbers, np.int32), spacing)


def _cut_necks(pieces: np.ndarray, numbers: np.ndarray, spacing: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Режет куски по тонким перешейкам: два зуба с одним номером, сросшиеся краями коронок, расходятся."""
    out = np.zeros_like(pieces)
    result = [0]
    steps = max(1, int(np.ceil(NECK_MM / min(spacing) - 1e-9)))
    cross = ndimage.generate_binary_structure(3, 1)
    for pid, box in enumerate(ndimage.find_objects(pieces), 1):
        if box is None:
            continue
        area = tuple(slice(max(0, b.start - 1), min(n, b.stop + 1)) for b, n in zip(box, pieces.shape))
        piece = pieces[area] == pid
        mask = np.pad(piece, 1)
        # сердцевина куска: всё, что дальше NECK_MM от края. Два зуба, сросшиеся тонким перешейком, дают две сердцевины
        core = (ndimage.binary_erosion(mask, cross, iterations=steps, border_value=0)
                if float(mask.sum()) * float(np.prod(spacing)) >= TOOTH_VOLUME else np.zeros((1, 1, 1), bool))
        cores, count = ndimage.label(core)
        if count <= 1:
            out[area][piece] = len(result)
            result.append(numbers[pid])
            continue
        grown = np.zeros(cores.shape, np.int32)
        best = np.full(cores.shape, np.inf)
        sizes = {k: int((cores == k).sum()) for k in range(1, count + 1)}
        for k in sorted(sizes, key=lambda index: (-sizes[index], index)):      # при равном расстоянии воксель достаётся большему куску
            distance = ndimage.distance_transform_edt(cores != k, sampling=spacing)
            closer = distance < best
            best[closer], grown[closer] = distance[closer], k
        grown[~mask] = 0                                            # каждый воксель куска уходит к ближайшей сердцевине
        grown = grown[1:-1, 1:-1, 1:-1]
        for k in range(1, count + 1):
            out[area][grown == k] = len(result)
            result.append(numbers[pid])
    return out, np.array(result, np.int32)


def _measure(pieces: torch.Tensor, numbers: np.ndarray, spacing: Sequence[float]) -> List[_Part]:
    """Объём, поверхность и касания кусков."""
    count = len(numbers)
    volumes = torch.zeros(count, dtype=torch.int64, device=pieces.device)
    for layer in pieces.split(64):
        volumes += torch.bincount(layer.reshape(-1), minlength=count)
    volumes = volumes.cpu().numpy() * float(np.prod(spacing))
    volumes[0] = 0.
    surfaces, contacts = np.zeros(count), {}
    for dim in range(3):
        area = float(np.prod([s for d, s in enumerate(spacing) if d != dim]))
        for before, after in _faces(pieces, dim):
            differ = before != after
            pair = torch.stack([before[differ], after[differ]]).long()
            faces = torch.bincount(pair.reshape(-1), minlength=count)
            surfaces += faces.cpu().numpy() * area
            pair = pair[:, (pair > 0).all(0)]
            code, faces = torch.unique(pair.amin(0) * count + pair.amax(0), return_counts=True)
            for c, f in zip(code.tolist(), faces.tolist()):
                contacts[divmod(c, count)] = contacts.get(divmod(c, count), 0.) + f * area

    main = {}
    for piece in range(1, count):
        if volumes[piece] > volumes[main.get(numbers[piece], 0)]:
            main[numbers[piece]] = piece
    parts = [_Part(piece, int(numbers[piece]), float(volumes[piece]), float(surfaces[piece]),
                   whole=main[numbers[piece]] == piece or volumes[piece] >= TOOTH_VOLUME,
                   main=main[numbers[piece]] == piece) for piece in range(1, count)]
    for (a, b), area in contacts.items():
        a, b = parts[a - 1], parts[b - 1]
        a.contacts[b] = b.contacts[a] = area
    return parts


def _faces(pieces: torch.Tensor, dim: int):
    """Пары соседних вокселей вдоль dim, частями. Края массива соседствуют с пустотой."""
    size = pieces.shape[dim]
    for edge in (0, size - 1):
        layer = pieces.select(dim, edge)
        yield layer, torch.zeros_like(layer)
    for start in range(0, size - 1, 64):
        length = min(64, size - 1 - start)
        yield pieces.narrow(dim, start, length), pieces.narrow(dim, start + 1, length)


def _unite(parts: List[_Part]) -> List[str]:
    """Собирает зубы, начиная с самых тесных касаний. parts меняется на месте: остаются собранные зубы."""
    warnings = []
    while True:
        best = None
        for a in parts:
            for b, area in a.contacts.items():
                if (a.volume, a.pieces[0]) > (b.volume, b.pieces[0]):
                    continue                                    # каждую пару смотрим один раз, от меньшего
                share = area / a.surface
                if share >= _needed(a, b) and (best is None or share > best[0]):
                    best = share, a, b
        if best is None:
            break
        _, small, large = best
        large.absorb(small)
        parts.remove(small)

    for part in sorted(parts, key=lambda p: p.number):
        rivals = [n for n in part.volumes if n in part.main and n != part.number
                  and part.volumes[n] >= DOUBT * part.volume]
        if rivals:
            warnings.append(f'зуб {_fdi(part.number)}: сеть колебалась между номерами '
                            f'{", ".join(str(_fdi(n)) for n in sorted([part.number, *rivals]))}, проверьте номер')
        for other, area in part.contacts.items():
            if (part.whole and other.whole and part.number < other.number and _jaw(part) == _jaw(other)
                    and area / min(part.surface, other.surface) >= FRAGMENT_CONTACT):
                warnings.append(f'зубы {_fdi(part.number)} и {_fdi(other.number)} касаются необычно сильно, '
                                f'проверьте, не один ли это зуб')
    for warning in warnings:
        print(f'!!! {warning}', flush=True)
    return warnings


def _needed(small: _Part, large: _Part) -> float:
    """Доля поверхности меньшего куска, начиная с которой оба - один зуб."""
    if not (small.whole and large.whole):
        return FRAGMENT_CONTACT
    # зубы разных челюстей смыкаются, а зачаток постоянного зуба лежит между корнями молочного: это разные зубы
    same = _jaw(small) == _jaw(large) and (small.number > 100) == (large.number > 100)
    return TOOTH_CONTACT if same else float('inf')


def _fdi(number: int) -> int:
    return number - 100 if number > 100 else number


def _jaw(part: _Part) -> str:
    return 'верх' if _fdi(part.number) // 10 in (1, 2, 5, 6) else 'низ'

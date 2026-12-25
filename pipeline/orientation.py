"""
Ориентация снимка и стороны пациента.

Сети видят только массив чисел и ничего не знают о заголовке файла, а право и лево различают по направлению осей
массива. Один и тот же снимок можно записать в файл восемью и более способами (LPS, LAS, RAS...), поэтому перед каждой
сетью массив разворачивается так, как были записаны снимки, на которых её учили, а ответ возвращается обратно.
"""
from typing import Sequence, Tuple

OPPOSITE = {'L': 'R', 'R': 'L', 'A': 'P', 'P': 'A', 'S': 'I', 'I': 'S'}


class Orientation:
    """
    Перевод массива (z, y, x) из ориентации source в target и обратно. Коды осей - как у nibabel.aff2axcodes, в порядке
    x, y, z: буква показывает, куда растёт индекс (L - к левой стороне пациента).
    """

    def __init__(self, source: Sequence[str], target: Sequence[str]):
        self.axis, self.reverse = [], []                   # для каждой оси target: какая это ось source и перевёрнута ли
        for code in target:
            match = [i for i, s in enumerate(source) if s in (code, OPPOSITE[code])]
            if len(match) != 1:
                raise ValueError(f'непонятная ориентация снимка: {source}')
            self.axis.append(match[0])
            self.reverse.append(source[match[0]] != code)
        self._order = [2 - a for a in reversed(self.axis)]                     # то же в порядке измерений z, y, x
        self._flip = [2 - i for i, r in enumerate(self.reverse) if r]

    def apply(self, volume):
        volume = volume.permute(*self._order)
        return volume.flip(self._flip) if self._flip else volume

    def undo(self, volume):
        volume = volume.flip(self._flip) if self._flip else volume
        return volume.permute(*[self._order.index(d) for d in range(3)]).contiguous()

    def shape(self, xyz: Sequence[int]) -> Tuple[int, ...]:
        """Размер сетки source (x, y, z) -> размер развёрнутого массива (z, y, x)."""
        return tuple(xyz[a] for a in reversed(self.axis))

    def spacing(self, xyz: Sequence[float]) -> Tuple[float, ...]:
        """Шаг сетки source (x, y, z) -> шаг развёрнутого массива в порядке измерений (z, y, x)."""
        return tuple(xyz[a] for a in reversed(self.axis))

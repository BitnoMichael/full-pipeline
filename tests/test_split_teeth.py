"""
Один зуб - один номер. Данные придуманные, сеть заменена готовым ответом, видеокарта не нужна.

    python -m unittest discover tests
"""
import os
import sys
import tempfile
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor

import nibabel as nib
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pipeline.run import Clock, process_universal, universal_table                       # noqa: E402
from pipeline.teeth import unite_split_teeth                                             # noqa: E402
from pipeline.volume_io import Geometry, Volume                                          # noqa: E402

SPACING = (0.5, 0.5, 0.5)
JAW = 51


def jaw(*teeth) -> torch.Tensor:
    """Кость, в которой стоят зубы 8 x 8 x 16 мм: по одному на каждые 16 вокселей вдоль x, соседи касаются вплотную."""
    labels = torch.full((40, 24, 16 * max(4, len(teeth))), JAW, dtype=torch.uint8)
    for i, number in enumerate(teeth):
        labels[4:36, 4:20, 16 * i:16 * (i + 1)] = number
    # тело зуба уже коронки: соседи касаются только коронками, как в жизни
    for i in range(len(teeth)):
        labels[4:32, :, 16 * i:16 * i + 2] = JAW
    return labels


def marble(labels: torch.Tensor, number: int, other: int, share: float) -> torch.Tensor:
    """Пёстрый зуб: доля share его вокселей под чужим номером, крупными пятнами, как у сети."""
    noise = torch.rand(1, 1, *[s // 5 + 2 for s in labels.shape], generator=torch.Generator().manual_seed(5))
    noise = torch.nn.functional.interpolate(noise, size=labels.shape, mode='trilinear')[0, 0]
    tooth = labels == number
    result = labels.clone()
    result[tooth & (noise < torch.quantile(noise[tooth], share))] = other
    return result


class SplitTeethTest(unittest.TestCase):
    def test_marbled_tooth_gets_the_number_with_more_volume(self):
        healthy = jaw(13, 14, 16)                               # зуба 15 нет: сеть не знает, 14 это или 15
        labels = marble(healthy, 14, 15, 0.35)

        warnings = unite_split_teeth(labels, SPACING)

        self.assertTrue(torch.equal(labels, healthy))
        self.assertEqual(warnings, ['зуб 14: сеть колебалась между номерами 14, 15, проверьте номер'])

    def test_fragment_inside_a_tooth_joins_it_silently(self):
        healthy = jaw(31, 32, 33)
        labels = healthy.clone()
        labels[10:16, 8:14, 20:26] = 33                         # кусок зуба 32 под номером соседа

        self.assertEqual(unite_split_teeth(labels, SPACING), [])
        self.assertTrue(torch.equal(labels, healthy))

    def test_root_tip_with_a_foreign_number_joins_the_tooth(self):
        healthy = jaw(35, 36, 37)
        labels = healthy.clone()
        labels[4:8][labels[4:8] == 36] = 35                     # четверть корня

        self.assertEqual(unite_split_teeth(labels, SPACING), [])
        self.assertTrue(torch.equal(labels, healthy))

    def test_two_teeth_never_share_a_number(self):
        healthy = jaw(13, 14, 15)
        healthy[32:36, 4:20, 32] = JAW                          # зубы 14 и 15 не касаются
        labels = marble(healthy, 14, 15, 0.7)                   # чужого номера больше, но зуб 15 уже есть

        unite_split_teeth(labels, SPACING)

        self.assertTrue(torch.equal(labels, healthy))

    def test_teeth_glued_by_one_number_keep_their_own_numbers(self):
        healthy = jaw(13, 14, 15)
        labels = marble(healthy, 14, 15, 0.7)                   # пятно 15 срослось с зубом 15 краем коронки
        tooth14, tooth15 = (slice(4, 36), slice(4, 20), slice(16, 32)), (slice(4, 36), slice(4, 20), slice(32, 48))

        unite_split_teeth(labels, SPACING)

        for region, number in ((tooth14, 14), (tooth15, 15)):
            tooth = labels[region] != JAW
            self.assertGreater((labels[region][tooth] == number).float().mean().item(), 0.98)

    def test_healthy_neighbours_stay_apart(self):
        labels = jaw(11, 12, 13, 14, 15, 16)
        before = labels.clone()

        self.assertEqual(unite_split_teeth(labels, SPACING), [])
        self.assertTrue(torch.equal(labels, before))

    def test_teeth_of_different_jaws_and_generations_stay_apart(self):
        for first, second in ((14, 44), (155, 15), (22, 32)):
            with self.subTest(first=first, second=second):
                labels = torch.zeros((20, 16, 16), dtype=torch.uint8)
                labels[2:6, 3:13, 3:13] = first                 # две плитки 5 x 5 x 2 мм смыкаются всей гранью
                labels[6:10, 3:13, 3:13] = second               # касание 25 мм2, доля поверхности 0.28: больше порога
                before = labels.clone()

                unite_split_teeth(labels, SPACING)

                self.assertTrue(torch.equal(labels, before))

    def test_baby_tooth_is_named_without_the_offset(self):
        healthy = jaw(153, 154, 116)
        healthy[healthy == 116] = 156 - 140                     # 16
        labels = marble(healthy, 154, 155, 0.35)

        warnings = unite_split_teeth(labels, SPACING)

        self.assertTrue(torch.equal(labels, healthy))
        self.assertEqual(warnings, ['зуб 54: сеть колебалась между номерами 54, 55, проверьте номер'])

    def test_unclear_contact_is_reported_and_not_touched(self):
        labels = torch.zeros((60, 20, 20), dtype=torch.uint8)   # разрез поперёк: доля поверхности между порогами
        labels[2:30, 4:16, 4:16], labels[30:58, 4:16, 4:16] = 24, 25
        before = labels.clone()

        warnings = unite_split_teeth(labels, SPACING)

        self.assertTrue(torch.equal(labels, before) and len(warnings) == 0)            # 144 / 1632 = 0.09: ещё соседи
        labels[2:14] = labels[46:58] = 0                        # зубы короче, доля больше: 144 / 1056 = 0.14
        before = labels.clone()
        self.assertEqual(unite_split_teeth(labels, SPACING),
                         ['зубы 24 и 25 касаются необычно сильно, проверьте, не один ли это зуб'])
        self.assertTrue(torch.equal(labels, before))

    def test_result_does_not_depend_on_orientation(self):
        labels = marble(jaw(43, 44, 45), 44, 43, 0.4)
        for order, flips in (((2, 1, 0), (0,)), ((1, 0, 2), (1, 2))):
            with self.subTest(order=order):
                turned, plain = labels.permute(*order).flip(flips).contiguous(), labels.clone()
                unite_split_teeth(turned, SPACING)
                unite_split_teeth(plain, SPACING)
                self.assertTrue(torch.equal(turned, plain.permute(*order).flip(flips)))

    def test_scan_without_teeth(self):
        labels = torch.full((70, 9, 9), JAW, dtype=torch.uint8)

        self.assertEqual(unite_split_teeth(labels, SPACING), [])
        self.assertTrue(bool((labels == JAW).all()))

    def test_masks_on_disk_are_united(self):
        """Весь путь профиля universal: ответ сети -> файлы и предупреждения."""
        healthy = jaw(13, 14, 16)
        marbled = marble(healthy, 14, 15, 0.35)
        classes = torch.zeros(256, dtype=torch.uint8)
        classes[universal_table('cpu')[1:56].long()] = torch.arange(1, 56, dtype=torch.uint8)
        network = types.SimpleNamespace(segment=lambda *_: classes[marbled.int()], collapsed=0, windows=1)
        model = Future()
        model.set_result(network)
        affine = np.diag([-0.5, -0.5, 0.5, 1.])                 # LPS, как у сети: массив не разворачивается
        header = nib.Nifti1Image(np.zeros(marbled.shape[::-1], np.int16), affine).header
        volume = Volume('', np.zeros(tuple(marbled.shape), np.int16), 1., 0., header, affine)
        geometry = Geometry(SPACING, (0., 0., 0.), (1., 0., 0., 0., 1., 0., 0., 0., 1.))
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(3) as writers:
            result = process_universal(volume, geometry, ('L', 'P', 'S'), {'universal': model}, folder,
                                       torch.device('cpu'), Clock(), writers)
            combined = np.asarray(nib.load(os.path.join(folder, 'combined_labels.nii.gz')).dataobj)
            teeth = np.asarray(nib.load(os.path.join(folder, 'teeth_only.nii.gz')).dataobj)

        expected = healthy.numpy().transpose(2, 1, 0)
        self.assertTrue(np.array_equal(combined, expected))
        self.assertTrue(np.array_equal(teeth, np.where(expected == JAW, 0, expected)))
        self.assertIn('зуб 14: сеть колебалась между номерами 14, 15, проверьте номер', result['warnings'])


if __name__ == '__main__':
    unittest.main()

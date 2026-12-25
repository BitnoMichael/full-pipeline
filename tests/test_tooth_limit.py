"""
Срыв окна: сеть приняла за один зуб всю кость. Данные придуманные, сеть заменена готовыми ответами, видеокарта не нужна.

    python -m unittest discover tests
"""
import os
import sys
import types
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from pipeline.predictor import Predictor, ToothLimit                                     # noqa: E402
from pipeline.run import check_sizes, universal_table                                    # noqa: E402

CLASSES, SIZE = 6, 20                               # 0 фон, 1-3 зубы, 4 и 5 челюсти; окно 20x20x20 вокселей по 1 мм


def predictor(limit=1000.) -> Predictor:
    p = Predictor('проверка', torch.device('cpu'), 0.5, False, limit=ToothLimit((1, 3), (4, 5), limit))
    p.configuration_manager = types.SimpleNamespace(spacing=[1., 1., 1.])
    return p


def answer(labels: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Ответ сети: labels на первом месте, second на втором, остальное далеко позади."""
    logits = torch.full((1, CLASSES, SIZE, SIZE, SIZE), 20.)
    logits[0].scatter_(0, second[None], 30.)
    logits[0].scatter_(0, labels[None], 35.)
    return logits


def volume(value=0) -> torch.Tensor:
    return torch.full((SIZE,) * 3, value, dtype=torch.long)


class ToothLimitTest(unittest.TestCase):
    def test_healthy_window_is_untouched(self):
        labels, second = volume(4), volume(0)
        labels[:9, :9, :9] = 1                      # 729 мм3
        logits, p = answer(labels, second), predictor()
        self.assertTrue(torch.equal(p._mistrust_collapsed(logits.clone()), logits))
        self.assertEqual(p.collapsed, 0)

    def test_collapsed_window_gives_bone_to_jaws(self):
        labels, second = volume(0), volume(0)
        labels[:, :, 5:15] = 2                      # 4000 мм3 "зуба"
        second[:10, :, 5:15] = 4
        second[10:, :, 5:15] = 5
        p = predictor()
        best = p._mistrust_collapsed(answer(labels, second))[0].argmax(0)
        self.assertEqual(p.collapsed, 1)
        self.assertTrue((best[:10, :, 5:15] == 4).all() and (best[10:, :, 5:15] == 5).all())
        self.assertTrue((best[:, :, :5] == 0).all() and (best[:, :, 15:] == 0).all())

    def test_bone_does_not_become_background(self):
        labels, second = volume(2), volume(0)       # зуб первый, фон второй, челюсти далеко позади
        logits = answer(labels, second)
        logits[0, 5] = 25.
        self.assertTrue((predictor()._mistrust_collapsed(logits)[0].argmax(0) == 5).all())

    def test_no_tooth_dust_between_voxels(self):
        """Маска пишется в мелкой сетке: между костью и фоном зуб не должен оказаться первым."""
        logits = answer(volume(2), volume(0))
        logits[0, :, :, :, 10:] = torch.tensor([35., 0, 34.5, 0, 25, 0])[:, None, None, None]      # фон чуть впереди зуба
        logits[0, :, :, :, :10] = torch.tensor([30., 0, 31., 0, 30.8, 0])[:, None, None, None]     # зуб чуть впереди кости
        fine = torch.nn.functional.interpolate(predictor()._mistrust_collapsed(logits), scale_factor=4., mode='trilinear')
        self.assertFalse((fine[0].argmax(0) == 2).any())

    def test_healthy_neighbour_decides(self):
        bone, tooth = volume(4), volume(1)
        p = predictor()
        collapsed = p._mistrust_collapsed(answer(volume(2), bone))
        healthy = answer(tooth, bone)
        self.assertTrue(((collapsed + 0.5 * healthy)[0].argmax(0) == 1).all())

    def test_half_precision_keeps_order_at_window_corner(self):
        """В углу снимка вес окна меньше 1e-6: ответ не должен раствориться в округлении."""
        p = predictor()
        logits = p._mistrust_collapsed(answer(volume(2), volume(4)).half()) * torch.tensor(1e-6).half()
        self.assertTrue((logits[0].argmax(0) == 4).all())

    def test_limit_matches_network_classes(self):
        """Классы, которым не верит ToothLimit в load_models, - это именно зубы, а кость - челюсти и канал."""
        table = universal_table('cpu').tolist()
        self.assertTrue(all(11 <= label <= 48 or 151 <= label <= 185 for label in table[1:53]))
        self.assertEqual(sorted(table[53:56]), [51, 52, 55])


class CheckSizesTest(unittest.TestCase):
    def test_only_impossible_tooth_is_reported(self):
        labels = torch.zeros((40, 40, 40), dtype=torch.uint8)
        labels[:10, :10, :10] = 36                  # 1000 мм3 - обычный моляр
        labels[20:] = 51                            # челюсть может быть любой
        self.assertEqual(check_sizes(labels, (1., 1., 1.)), [])
        labels[:5, 10:] = 18                        # 6000 мм3
        problems = check_sizes(labels, (1., 1., 1.))
        self.assertEqual(len(problems), 1)
        self.assertIn('зуб 18', problems[0])


if __name__ == '__main__':
    unittest.main()

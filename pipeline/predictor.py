"""
Предсказание одной сетью nnU-Net целиком на видеокарте, без промежуточных файлов.

Скользящее окно, пересчёт логитов к исходной сетке и argmax делает nnUNetPredictorStreaming из nnU-Net 2.9: он
выполняет их за один проход на видеокарте. Здесь добавлено то, чего в нём нет:
  * подготовка снимка (обрезка нулей, нормализация, кубический пересчёт) на видеокарте, см. resample.py;
  * сеть U-Mamba из TIPs, см. umamba.py;
  * сегментация возвращается тензором на видеокарте: дальше с ней работают там же.
"""
import io
import itertools
import os
import threading
import weakref
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.preprocessing.resampling.default_resampling import compute_new_shape, determine_do_sep_z_and_axis
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.serialization import torch_load_restricted
from batchgenerators.utilities.file_and_folder_operations import load_json

from .resample import resize_cubic
from .umamba import build_umamba_bot


@dataclass(frozen=True)
class ToothLimit:
    """
    Как узнать окно, в котором сеть сорвалась: приняла кость за один огромный зуб. Чаще всего это окна позади зубного ряда,
    зубов в них мало или нет. От яркости снимка срывы зависят непредсказуемо: одна и та же поправка один снимок лечит, а
    другой портит. Самый большой зуб в здоровом окне - 1.4 см3, в сорвавшемся бывает до 35 см3 (пять пациентов).
    """
    teeth: Tuple[int, int]                    # классы отдельных зубов: первый и последний
    bones: Tuple[int, ...]                    # чем на самом деле может быть кость в таком окне
    volume: float = 4000.                     # мм3. С запасом: ложная тревога хуже, она отнимает у окна настоящие зубы


class Predictor(nnUNetPredictorStreaming):
    # Ядра Triton движка экономят полсекунды на снимок, но в новом контейнере 4-5 секунд компилируются. Ответ тот же
    _use_triton_kernels = False
    # Вес сорвавшегося окна рядом со здоровыми. Не ноль: угол снимка бывает виден только из него
    WHISPER = 0.1

    def __init__(self, name: str, device: torch.device, tile_step_size: float, use_mirroring: bool,
                 mirror_batch: int = 1, compile_network: bool = False, limit: Optional[ToothLimit] = None):
        super().__init__(tile_step_size=tile_step_size, use_gaussian=True, use_mirroring=use_mirroring,
                         perform_everything_on_device=True, device=device, allow_tqdm=False, quiet=True,
                         compile=False, feature_ring=False)
        self.name = name
        self.mirror_batch = max(1, mirror_batch)
        self.compile_network = compile_network
        self.limit = limit
        self.windows = self.collapsed = 0                                # окон в последнем снимке, из них сорвалось

    # ------------------------------------------------------------------------------------------- загрузка модели ----
    def load(self, model_dir: str, fold: str, checkpoints: Sequence[str]) -> 'Predictor':
        """Первый найденный чекпойнт из checkpoints. Веса читаются прямо из model_dir, без копирования."""
        candidates = [os.path.join(model_dir, f'fold_{fold}', c) for c in checkpoints]
        path = next((c for c in candidates if os.path.isfile(c)), None)
        if path is None:
            raise FileNotFoundError(f'{self.name}: нет ни одного из файлов весов: {candidates}')
        plans, dataset = load_json(os.path.join(model_dir, 'plans.json')), load_json(
            os.path.join(model_dir, 'dataset.json'))
        checkpoint = _load_checkpoint(path)
        trainer, configuration = checkpoint['trainer_name'], checkpoint['init_args']['configuration']
        plans_manager = PlansManager(plans)
        config = plans_manager.get_configuration(configuration)
        labels = plans_manager.get_label_manager(dataset)
        channels = determine_num_input_channels(plans_manager, config, dataset)

        with torch.device('meta'):                       # без случайной инициализации: веса сразу из чекпойнта
            if trainer == 'nnUNetTrainerUMambaBot':
                network = build_umamba_bot(load_json(os.path.join(model_dir, 'plans.json')), configuration, channels,
                                           labels.num_segmentation_heads)
            else:
                network = get_network_from_plans(
                    config.network_arch_class_name, config.network_arch_init_kwargs,
                    config.network_arch_init_kwargs_req_import, channels, labels.num_segmentation_heads,
                    allow_init=False, deep_supervision=False)
        weights = {k: v.to(self.device) for k, v in _unique(checkpoint['network_weights'], self.device).items()}
        network.load_state_dict(weights, assign=True)
        network.eval().requires_grad_(False)
        self.manual_initialization(network, plans_manager, config, [weights], dataset, trainer,
                                   checkpoint.get('inference_allowed_mirroring_axes'))
        self._loaded_parameters = (weakref.ref(network), weights)        # веса уже в сети, повторно не копировать
        if self.compile_network:
            self.network = torch.compile(network, dynamic=False)         # сама компиляция - при первом проходе
        return self

    # ------------------------------------------------------------------------------------------------ подготовка ----
    @torch.inference_mode()
    def preprocess(self, channels: List[torch.Tensor], spacing: Sequence[float], slope: float = 1.,
                   intercept: float = 0., full_shape: Optional[Sequence[int]] = None) -> Tuple[torch.Tensor, dict]:
        """
        channels: тензоры (z, y, x) любого числового типа на видеокарте; истинное значение нулевого канала равно
        value * slope + intercept. Шаги те же и в том же порядке, что в DefaultPreprocessor.run_case_npy.
        full_shape: каналы уже пересчитаны на сетку сети из снимка такого размера, spacing - шаг того снимка.
        """
        if full_shape is not None:
            return self._already_resampled(channels, [float(s) for s in spacing], slope, intercept, tuple(full_shape))
        forward = self.plans_manager.transpose_forward
        channels = [c.permute(*forward) for c in channels]
        scales = [(slope, intercept)] + [(1., 0.)] * (len(channels) - 1)
        spacing = [float(s) for s in spacing]
        original_spacing = [spacing[i] for i in forward]
        full_shape = tuple(channels[0].shape)
        bbox = _nonzero_bbox([c != -b / a for c, (a, b) in zip(channels, scales)])
        channels = [c[tuple(slice(*b) for b in bbox)] for c in channels]
        shape = tuple(channels[0].shape)
        target = [o if t is None else t for t, o in zip(self.configuration_manager.spacing, original_spacing)]
        new_shape = compute_new_shape(shape, original_spacing, target)
        properties = {'spacing': spacing, 'shape_before_cropping': full_shape, 'bbox_used_for_cropping': bbox,
                      'shape_after_cropping_and_before_resampling': shape}

        if determine_do_sep_z_and_axis(None, original_spacing, target)[0]:
            # сильно анизотропный снимок: у nnU-Net для него отдельная ветка, считаем её родным кодом
            volume = torch.stack([(c.float() * a + b) for c, (a, b) in zip(channels, scales)]).cpu().numpy()
            backward = self.plans_manager.transpose_backward
            data, _, inner = DefaultPreprocessor(verbose=False).run_case_npy(
                volume.transpose(0, *[i + 1 for i in backward]), None, {'spacing': spacing}, self.plans_manager,
                self.configuration_manager, self.dataset_json)
            return torch.from_numpy(np.ascontiguousarray(data)).to(self.device), properties

        out = []
        for i, (c, (a, b)) in enumerate(zip(channels, scales)):
            out.append(resize_cubic(c, new_shape, prepare=self._normalizer(i, c, a, b)))
        return torch.stack(out), properties

    def _already_resampled(self, channels, spacing, slope, intercept, full_shape) -> Tuple[torch.Tensor, dict]:
        """Остаётся нормализация: она линейна, поэтому после пересчёта сетки даёт то же, что и до него."""
        forward = self.plans_manager.transpose_forward
        channels = [c.permute(*forward) for c in channels]
        full_shape = tuple(full_shape[i] for i in forward)
        original_spacing = [spacing[i] for i in forward]
        target = self.configuration_manager.spacing
        shape, expected = tuple(channels[0].shape), compute_new_shape(full_shape, original_spacing, target)
        if len(target) != 3 or max(abs(a - b) for a, b in zip(shape, expected)) > 1:
            raise ValueError(f'уменьшенный снимок {shape} не в сетке сети: из {full_shape} с шагом {original_spacing} '
                             f'мм должно получиться {tuple(int(n) for n in expected)}')
        data = [self._normalizer(i, c, a, b)(c) for i, (c, (a, b)) in
                enumerate(zip(channels, [(slope, intercept)] + [(1., 0.)] * (len(channels) - 1)))]
        return torch.stack(data), {
            'spacing': spacing, 'shape_before_cropping': full_shape,
            'bbox_used_for_cropping': [[0, n] for n in full_shape],
            'shape_after_cropping_and_before_resampling': full_shape}

    def _normalizer(self, channel: int, volume: torch.Tensor, slope: float, intercept: float):
        scheme = self.configuration_manager.normalization_schemes[channel]
        if self.configuration_manager.use_mask_for_norm[channel]:
            raise NotImplementedError('use_mask_for_norm: этими сетями не используется')
        if scheme == 'CTNormalization':
            p = self.plans_manager.foreground_intensity_properties_per_channel[str(channel)]
            low, high, mean, std = p['percentile_00_5'], p['percentile_99_5'], p['mean'], max(p['std'], 1e-8)
            return lambda x: x.float().mul_(slope).add_(intercept).clamp_(low, high).sub_(mean).div_(std)
        if scheme == 'ZScoreNormalization':
            mean, std = _mean_std(volume, slope, intercept)
            return lambda x: x.float().mul_(slope).add_(intercept).sub_(mean).div_(max(std, 1e-8))
        raise NotImplementedError(f'нормализация {scheme}')

    # ---------------------------------------------------------------------------------------------- предсказание ----
    @torch.inference_mode()
    def segment(self, channels: List[torch.Tensor], spacing: Sequence[float], slope: float = 1.,
                intercept: float = 0., full_shape: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Каналы (z, y, x) -> метки uint8 в той же сетке (в сетке full_shape, если она задана), на видеокарте."""
        data, properties = self.preprocess(channels, spacing, slope, intercept, full_shape)
        self.windows = self.collapsed = 0
        return self._predict_case(data, properties, None, torch.half)

    @torch.inference_mode()
    def _internal_maybe_mirror_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        logits = self._predict_window(x)
        self.windows += 1
        return logits if self.limit is None else self._mistrust_collapsed(logits)

    def _mistrust_collapsed(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Ответ окна (1, классы, z, y, x). Если какой-то зуб в нём больше возможного, окно теряет право называть зубы: везде,
        где зуб обогнал кость, они меняются местами. Кость от фона такое окно отличает верно. Голос его становится тихим,
        поэтому настоящие зубы в нём называют соседние окна.
        """
        first, last = self.limit.teeth
        best = logits[0].argmax(0)
        voxels = torch.bincount(best.reshape(-1), minlength=logits.shape[1])[first:last + 1].max()
        if float(voxels) * float(np.prod(self.configuration_manager.spacing)) <= self.limit.volume:
            return logits
        self.collapsed += 1
        out, bones = logits[0], list(self.limit.bones)
        out.sub_(out.amax(0))
        # не только там, где зуб победил: рядом с фоном он бывает вторым и при пересчёте в мелкую сетку вышел бы первым
        gap = (out[first:last + 1].amax(0) - out[bones].amax(0)).clamp_(min=0)
        out[bones] += gap
        out[first:last + 1] -= gap
        return logits.mul_(self.WHISPER)

    def _predict_window(self, x: torch.Tensor) -> torch.Tensor:
        """Как в nnU-Net, но отражённые копии плитки можно подавать пачками (mirror_batch)."""
        if self.mirror_batch == 1 or not self.use_mirroring or self.allowed_mirroring_axes is None:
            return super()._internal_maybe_mirror_and_predict(x)
        axes = [m + 2 for m in self.allowed_mirroring_axes]
        flips = [c for i in range(len(axes) + 1) for c in itertools.combinations(axes, i)]
        total = None
        for start in range(0, len(flips), self.mirror_batch):
            group = flips[start:start + self.mirror_batch]
            out = self.network(torch.cat([torch.flip(x, f) if f else x for f in group]))
            for k, f in enumerate(group):
                part = torch.flip(out[k:k + 1], f) if f else out[k:k + 1]
                total = part.clone() if total is None else total.add_(part)
        return total.div_(len(flips))

    def _revert_geometry(self, segmentation: np.ndarray, properties: dict) -> torch.Tensor:
        """Обратная вставка в кадр и перестановка осей, на видеокарте: для сотен миллионов вокселей это быстрее."""
        order = np.argsort([-s for s in segmentation.strides], kind='stable')          # как лежит в памяти
        inverse = [int(i) for i in np.argsort(order)]
        part = torch.from_numpy(np.ascontiguousarray(segmentation.transpose(order))).to(self.device)
        part = part.permute(*inverse)
        full_shape, bbox = properties['shape_before_cropping'], properties['bbox_used_for_cropping']
        if tuple(part.shape) != tuple(full_shape):
            full = torch.zeros(tuple(full_shape), dtype=part.dtype, device=self.device)
            full[tuple(slice(*b) for b in bbox)] = part
            part = full
        return part.permute(*self.plans_manager.transpose_backward).contiguous()


# torch_load_restricted на время чтения меняет общий для процесса список разрешённых типов: из двух потоков сразу его
# звать нельзя, один отменит разрешения другого
_unpickle_lock = threading.Lock()


def _load_checkpoint(path: str) -> dict:
    """Файлы читаются с сетевого диска параллельно, разбираются (доли секунды) по одному."""
    with open(path, 'rb') as f:
        content = io.BytesIO(f.read())
    with _unpickle_lock:
        return torch_load_restricted(content, map_location='cpu')


def _unique(weights: dict, device: torch.device) -> dict:
    """В чекпойнтах энкодер записан дважды (encoder.* и decoder.encoder.*): на видеокарту каждый тензор едет один раз."""
    copies = {}
    out = {}
    for k, v in weights.items():
        key = (v.data_ptr(), tuple(v.shape), v.dtype)
        if key not in copies:
            copies[key] = v.to(device)
        out[k] = copies[key]
    return out


def _nonzero_bbox(masks: List[torch.Tensor]) -> List[List[int]]:
    mask = masks[0]
    for other in masks[1:]:
        mask = mask | other
    bbox = []
    for axis in range(3):
        line = mask.any(dim=[a for a in range(3) if a != axis][1]).any(dim=[a for a in range(3) if a != axis][0])
        index = torch.nonzero(line)[:, 0]
        bbox.append([int(index[0]), int(index[-1]) + 1] if len(index) else [0, mask.shape[axis]])
    return bbox


def _mean_std(volume: torch.Tensor, slope: float, intercept: float) -> Tuple[float, float]:
    """Среднее и стандартное отклонение (ddof=0) всего объёма в float64, кусками."""
    n, total, square = volume.numel(), 0., 0.
    parts = [volume[i:i + 32] for i in range(0, volume.shape[0], 32)]
    for part in parts:
        total += float(part.double().sum())
    mean = total / n
    for part in parts:
        square += float((part.double() - mean).square().sum())
    return mean * slope + intercept, (square / n) ** 0.5 * abs(slope)

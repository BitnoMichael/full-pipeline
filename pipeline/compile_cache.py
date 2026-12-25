"""
Кэш torch.compile между запусками.

Скомпилированные сети считают на 20-35% быстрее, но компиляция трёх сетей занимает около минуты, а контейнер каждый раз
начинает с чистого диска. Поэтому её результат хранится одним файлом в папке cache (отдельный том). Файл подходит
только к той же видеокарте и версии torch, это учтено в имени. Испорченный или чужой файл не мешает: сети просто
скомпилируются заново.
"""
import os
import re
import shutil
import tempfile

import torch

from .volume_io import publish


def available() -> bool:
    """torch.compile на видеокарте собирает ядра компилятором C. Без него пайплайн считает как обычно, только дольше."""
    return any(shutil.which(name) for name in (os.environ.get('CC') or 'gcc', 'cc', 'clang'))


def usable(folder: str) -> bool:
    return bool(folder) and os.path.isdir(folder) and os.access(folder, os.W_OK)


def _path(folder: str, variant: str) -> str:
    name = f'{torch.cuda.get_device_name()}-torch{torch.__version__}-{variant}'
    return os.path.join(folder, re.sub(r'[^A-Za-z0-9.+-]+', '_', name) + '.compiled')


def load(folder: str, variant: str) -> bool:
    path = _path(folder, variant)
    if not os.path.isfile(path):
        return False
    try:
        with open(path, 'rb') as f:
            return torch.compiler.load_cache_artifacts(f.read()) is not None
    except Exception as e:                              # кэш необязателен: без него только дольше
        print(f'Кэш компиляции не подошёл ({type(e).__name__}: {e}), сети скомпилируются заново', flush=True)
        return False


def save(folder: str, variant: str):
    try:
        artifacts = torch.compiler.save_cache_artifacts()
        if artifacts is None:
            return
        with tempfile.NamedTemporaryFile(delete=False) as t:
            t.write(artifacts[0])
        publish(t.name, _path(folder, variant))
        print(f'Кэш компиляции сохранён: {len(artifacts[0]) / 1e6:.0f} МБ, следующий запуск будет быстрее', flush=True)
    except Exception as e:                              # маски уже записаны, из-за кэша задачу не проваливаем
        print(f'Кэш компиляции не сохранён ({type(e).__name__}: {e})', flush=True)

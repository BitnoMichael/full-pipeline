#!/bin/bash
# Любая ошибка завершает задачу с ненулевым кодом: пустой или старый результат не выдаётся за готовый.
set -euo pipefail
cd /home/user
exec python -m pipeline.run "$@"

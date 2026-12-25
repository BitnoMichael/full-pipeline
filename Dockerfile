FROM python:3.12-slim

# Одна установка torch на все сети. CUDA приходит вместе с колёсами torch, от машины нужен только драйвер NVIDIA.
# Mamba считается на чистом PyTorch (pipeline/umamba.py), поэтому mamba-ssm и компилятор CUDA не нужны.
# компилятор C нужен torch.compile (ядра Triton)
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

RUN useradd --create-home --uid 1000 user
WORKDIR /home/user
COPY pipeline ./pipeline
COPY tools ./tools
COPY entrypoint.sh ./entrypoint.sh
RUN chmod +x entrypoint.sh && python -m compileall -q pipeline

USER user
ENTRYPOINT ["/home/user/entrypoint.sh"]

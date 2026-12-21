FROM docker.io/pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/conda/lib

WORKDIR /workspace

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements.txt

RUN python3 -m pip install --no-cache-dir --no-deps retinaface_pytorch==0.0.8 \
 && python3 -m pip install --no-cache-dir "albumentations>=1.3,<2"

ENV TORCH_HOME=/workspace/models/torch_cache

# Test dependencies last, so rebuilding for them reuses every runtime layer above.
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/requirements-dev.txt

CMD ["python3", "--version"]

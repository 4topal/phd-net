# Tag 2.7.0-cuda12.8-cudnn9-runtime, pinned by digest.
FROM docker.io/pytorch/pytorch@sha256:7db0e1bf4b1ac274ea09cf6358ab516f8a5c7d3d0e02311bed445f7e236a5d80

ENV PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    LD_LIBRARY_PATH=/usr/lib/wsl/lib:/opt/conda/lib

WORKDIR /workspace

COPY requirements.txt constraints.txt /tmp/
RUN python3 -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements.txt

RUN python3 -m pip install --no-cache-dir --no-deps retinaface_pytorch==0.0.8 \
 && python3 -m pip install --no-cache-dir -c /tmp/constraints.txt albumentations==1.4.24

ENV TORCH_HOME=/workspace/models/torch_cache

# Static ffmpeg 7 with libx264 for the H.264 robustness test (~30 MB; the apt package pulls in 115 MB).
RUN echo "imageio-ffmpeg==0.6.0 --hash=sha256:c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282" > /tmp/ffmpeg.txt \
 && python3 -m pip install --no-cache-dir --no-deps --require-hashes -r /tmp/ffmpeg.txt \
 && ln -s "$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" /usr/local/bin/ffmpeg

# Test dependencies last, so rebuilding for them reuses every runtime layer above.
COPY requirements-dev.txt /tmp/requirements-dev.txt
RUN python3 -m pip install --no-cache-dir -c /tmp/constraints.txt -r /tmp/requirements-dev.txt

CMD ["python3", "--version"]

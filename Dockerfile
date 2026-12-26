# MCTrack (IROS 2025): KITTI tracking benchmark on the authors' BaseVersion detections. CPU only.
#
# Build:
#   docker build -t mctrack:demo .
# Run (downloads the authors' VirConv file, 51 MB, from their Google Drive if <data> has no copy):
#   mkdir -p data && chmod 777 data
#   docker run --rm --cpus=3 --memory=24g -v "$PWD/data:/data" mctrack:demo
# Ablations (paper Tables 6 and 7, motion models), about 180 MB more for the CasA file:
#   docker run --rm --cpus=3 --memory=24g -v "$PWD/data:/data" mctrack:demo \
#     python docker/run_demo.py --ablation

# lap is not pinned upstream. The wheels of lap >= 0.5.12 do not import with the pinned
# NumPy 1.22.0, so lap 0.4.0 (the release available when MCTrack was published) is compiled.
FROM python:3.8-slim-bookworm AS lap
RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ \
 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.22.0 cython==0.29.37 setuptools==59.8.0 wheel==0.45.1 \
 && pip wheel --no-cache-dir --no-deps --no-build-isolation --wheel-dir /wheels lap==0.4.0

FROM python:3.8-slim-bookworm

# libgl1 and libglib2.0-0 are needed by opencv-python, which nuscenes-devkit installs.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/MCTrack
COPY --from=lap /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir /wheels/*.whl -r requirements.txt

COPY . .

ENV MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1 DATA_DIR=/data
RUN useradd --create-home demo && mkdir -p /data && chown demo /data
USER demo
CMD ["python", "docker/run_demo.py"]

# syntax=docker/dockerfile:1
# One image, two roles (set ROLE=master or ROLE=worker). Build:
#   docker build -t surface .                                  # lean: no PyTorch
#   docker build -t surface-ml --build-arg WITH_ML=1 .         # + crack classifier (CPU torch)
# Apple-silicon / ARM hosts: Open3D only ships an old (0.16) wheel for Python 3.10 on aarch64,
#   so build with  --build-arg PY_VERSION=3.10  there. See docs/DEPLOY_FREE.md.

ARG PY_VERSION=3.12

# ---------- stage 1: build the web UI (served by the master itself: one URL, no CORS) ----------
FROM node:22-slim AS web
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html vite.config.ts tsconfig*.json ./
COPY public ./public
COPY src ./src
ENV VITE_SAME_ORIGIN=1
RUN npm run build

# ---------- stage 2: runtime ----------
FROM python:${PY_VERSION}-slim
ARG WITH_ML=0
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
COPY backend/requirements-core.txt backend/requirements-ml.txt /tmp/req/
RUN pip install --no-cache-dir -r /tmp/req/requirements-core.txt \
    && if [ "$WITH_ML" = "1" ]; then \
         pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
         && pip install --no-cache-dir opt_einsum tqdm pillow; \
       fi

COPY backend ./backend
COPY PointCloudToMesh ./PointCloudToMesh
COPY StereoImage_to_pointCloud ./StereoImage_to_pointCloud
COPY --from=web /web/dist ./web
# RAFT-Stereo's source is git-ignored in this repo (its own folder's rule), so fetch it for ML images.
# Trained weights are NOT downloaded here: mount them (see docs/DEPLOY_FREE.md).
RUN if [ "$WITH_ML" = "1" ]; then \
      mkdir -p StereoImage_to_pointCloud/RAFT-Stereo \
      && curl -fsSL https://github.com/princeton-vl/RAFT-Stereo/archive/refs/heads/main.tar.gz \
         | tar xz --strip-components=1 -C StereoImage_to_pointCloud/RAFT-Stereo; \
    fi
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && useradd -m surface && mkdir -p /data && chown surface /data

ENV PYTHONPATH=/srv/backend:/srv \
    PYTHONUNBUFFERED=1 \
    SURFACE_STATIC_DIR=/srv/web \
    SURFACE_STORAGE_DIR=/data \
    SURFACE_MODEL_PATH=/srv/backend/model_store/best_model_sdnet2018.pth \
    PORT=8000
USER surface
EXPOSE 8000
VOLUME /data
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -fs http://localhost:${PORT}/api/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]

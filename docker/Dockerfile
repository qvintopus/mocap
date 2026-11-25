# Mocap env image. Built by: scripts/install.sh --mode docker
# Same manifest + locks as the native install -> identical tool versions.
# Weights/secrets/shots are NOT baked in: mounted as volumes (see compose.yaml).
FROM nvidia/cuda:12.8.1-base-ubuntu24.04
ARG UV_VERSION=0.13.4
ENV DEBIAN_FRONTEND=noninteractive LANG=C.UTF-8 MOCAP_IN_DOCKER=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      git curl ca-certificates ffmpeg xz-utils build-essential \
      libgl1 libegl1 libglib2.0-0 libsm6 libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0 libx11-6 libxext6 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -LsSf https://astral.sh/uv/${UV_VERSION}/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
WORKDIR /opt/mocap
COPY manifest.yaml ./
COPY reqs reqs
COPY locks locks
COPY scripts scripts
# components + envs + blender (no models; nvidia-smi absent at build time -> preflight warns only)
RUN scripts/install.sh --skip-models --yes \
    && rm -rf cache/uv cache/pixi cache/*.tar.xz
COPY pipeline pipeline
COPY workflows workflows
COPY docs docs
EXPOSE 8188
ENV MOCAP_COMFY_HOST=0.0.0.0
CMD ["pipeline/run.sh", "comfy"]

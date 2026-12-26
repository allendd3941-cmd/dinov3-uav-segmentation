# syntax=docker/dockerfile:1
# =============================================================================
# Development container for the UAV semantic-segmentation experiments.
#
# Build (UID/GID match the host user so the mounted /workspace has the right ownership):
#   docker build --build-arg UID=$(id -u) --build-arg GID=$(id -g) -t uav-seg .
#
# Run (detached; --ipc=host gives the DataLoader workers shared memory):
#   docker run -d --name uav-seg --hostname uav-seg --init --gpus all --ipc=host \
#     -v "$PWD":/workspace uav-seg sleep infinity
#
# Enter:        docker exec -it uav-seg tmux new -A -s main
# Stop / start: docker stop uav-seg  /  docker start uav-seg
#
# The versions the reported results were produced with are pinned in requirements.txt.
# =============================================================================
FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive
ARG USERNAME=dev
ARG UID=1000
ARG GID=1000
# PyTorch wheel index; an RTX 5090 needs a CUDA 12.8+ build
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu132

ENV TZ=Asia/Taipei \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# ---- System packages --------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        # basic tools
        ca-certificates curl wget gnupg sudo locales tzdata openssh-client \
        git git-lfs tmux vim nano less tree jq ripgrep fd-find bc file \
        htop btop nvtop procps psmisc lsof rsync \
        zip unzip p7zip-full pigz xz-utils zstd \
        # build tools (Python packages that compile native code)
        build-essential cmake ninja-build pkg-config \
        python3 python3-dev python3-venv python3-pip \
        # image libraries
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
        libjpeg-turbo8-dev libpng-dev libtiff-dev libwebp-dev \
        # paper build (paper/main.tex)
        texlive-latex-base texlive-latex-recommended texlive-latex-extra \
        texlive-fonts-recommended texlive-science lmodern cm-super latexmk \
    && ln -sf "$(command -v fdfind)" /usr/local/bin/fd \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone \
    && git lfs install --system \
    && rm -rf /var/lib/apt/lists/*

# uv (fast Python package installer)
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# tmux defaults: mouse, long scrollback, 256 colours
RUN printf '%s\n' \
        'set -g mouse on' \
        'set -g history-limit 100000' \
        'set -g default-terminal "tmux-256color"' \
        'set -sg escape-time 10' \
        'setw -g mode-keys vi' \
    > /etc/tmux.conf

# ---- Non-root user ----------------------------------------------------------
RUN if id ubuntu >/dev/null 2>&1; then userdel -r ubuntu; fi \
    && groupadd -f -g "$GID" "$USERNAME" \
    && useradd -m -u "$UID" -g "$GID" -s /bin/bash "$USERNAME" \
    && echo "$USERNAME ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/"$USERNAME" \
    && chmod 0440 /etc/sudoers.d/"$USERNAME" \
    && mkdir -p /workspace /opt/venv \
    && chown -R "$UID:$GID" /workspace /opt/venv

USER $USERNAME
ENV HOME=/home/$USERNAME
ENV VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$HOME/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    # large CUDA wheels occasionally exceed uv's default 30 s timeout
    UV_HTTP_TIMEOUT=300 \
    UV_HTTP_RETRIES=8 \
    # keep pretrained weights on the mounted workspace so rebuilding the container does not re-download them
    HF_HOME=/workspace/.cache/huggingface \
    TORCH_HOME=/workspace/.cache/torch

# ---- Python environment (/opt/venv, writable by the user) -------------------
RUN uv venv /opt/venv --python /usr/bin/python3 --seed \
    && uv pip install --no-cache --index-url "$TORCH_INDEX" torch==2.15.0 torchvision==0.29.2

RUN uv pip install --no-cache \
        timm==1.0.31 transformers==5.25.1 numpy==2.5.4 opencv-python-headless==5.1.0.95 \
        pandas==3.1.2 matplotlib==3.11.2 scikit-learn==1.9.1 pytest

WORKDIR /workspace
CMD ["bash"]

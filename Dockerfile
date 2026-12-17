FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ENV LANG=C.UTF-8

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      sudo ca-certificates curl wget git git-lfs openssh-client rsync \
      bash-completion less vim nano htop nvtop tmux zip unzip \
      build-essential pkg-config \
      python3 python3-dev python3-pip python3-venv python-is-python3 \
 && rm -rf /var/lib/apt/lists/* \
 && rm -f /usr/lib/python3.*/EXTERNALLY-MANAGED \
 && nvcc --version && python --version && sudo --version >/dev/null

LABEL org.opencontainers.image.source="https://github.com/Lumina55-AI/noctnode-cuda"

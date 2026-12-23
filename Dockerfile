FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ENV LANG=C.UTF-8

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates sudo git curl wget openssh-server vim nano tmux less jq htop file unzip procps iproute2 bind9-dnsutils iputils-ping git-lfs rsync bash-completion nvtop zip build-essential pkg-config python3 python3-dev python3-pip python3-venv python-is-python3 \
 && rm -f /etc/ssh/ssh_host_* \
 && rm -rf /var/lib/apt/lists/* \
 && test -f /usr/lib/python3.12/EXTERNALLY-MANAGED \
 && /usr/local/cuda/bin/nvcc --version && python --version && sudo --version >/dev/null && test -r /etc/skel/.bashrc

LABEL org.opencontainers.image.source="https://github.com/Lumina55-AI/noctnode-cuda"

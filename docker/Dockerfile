# Environment of the paper's training and inference runs (Qwen2.5-Omni SFT, GRPO, inference)
# and of the cascade with Qwen3-32B.
#
#   docker build -t medinstructbench -f docker/Dockerfile .
#   docker run --gpus all -it -v "$PWD":/app medinstructbench
#
# The base image provides Python 3.11, PyTorch 2.6.0 (CUDA 12.4), torchvision 0.21.0, torchaudio
# 2.6.0 and FlashAttention 2.7.4.post1. requirements-train.txt pins every other Python package
# to the version of the paper's image. The repository is mounted at run time, not copied.

FROM hiyouga/pytorch:th2.6.0-cu124-flashattn2.7.4-cxx11abi0-devel

ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_ROOT_USER_ACTION=ignore
SHELL ["/bin/bash", "-c"]
WORKDIR /app

# ffmpeg: frame extraction, and audio decoding by audioread (qwen-omni-utils)
RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    rm -rf /var/lib/apt/lists/*

COPY docker/requirements-train.txt /tmp/requirements-train.txt
RUN pip install --no-cache-dir --no-deps -r /tmp/requirements-train.txt && \
    pip check || true

CMD ["/bin/bash"]

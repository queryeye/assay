# Image for running Assay in a closed container (build it at the top of the repository).
#
#   docker build -t assay-local .
#   scripts/assay-docker --in ./assay-tutorial --out ./reports -- files /in/assay-tutorial/base ...
#
# - The default image has only the required dependencies (numpy and picklescan): files, shape, quant static on
#   safetensors, merge and report.
# - The checks that run a model (behavior, lens, trigger, actprobe, quant cross) and the other optional features need
#   extras of pyproject.toml. Name them with the build argument EXTRAS and give the image another name:
#     docker build --build-arg EXTRAS=hf      -t assay-local:hf .       (transformers and the CPU build of torch)
#     docker build --build-arg EXTRAS=hf,gguf -t assay-local:hf .       (the same, and reading GGUF files)
#   The base image has no compiler, so EXTRAS=run (llama-cpp-python, built from source) needs BASE_IMAGE as below.
# - torch comes from the index in TORCH_INDEX_URL, by default the one of the CPU builds. For a GPU, name the index of
#   the CUDA version your driver supports (see https://pytorch.org/get-started/locally/).
# - BASE_IMAGE replaces the base image, for example with one that has a compiler or a CUDA build of torch. It must have
#   Python 3.10 or later with pip, and groupadd and useradd. Pin it by digest as below.
# - The network is used only at build time (the base image, and packages from PyPI). It is not needed at run time
#   (scripts/assay-docker always starts the container with --network none).
# - Runs as an ordinary user (UID/GID 10001). scripts/assay-docker passes your UID:GID with --user, so the reports
#   are owned by you.
#
# The base image is pinned by both tag and digest. A tag can later be moved to different contents, but a digest
# names the contents themselves, so the same Dockerfile always builds on the same base. The digest is that of the
# multi-architecture index (amd64, arm64 and so on); the one matching the build machine is selected.
# To update: choose a new tag (for example python:3.12.N-slim-trixie), look up its digest with
#   docker buildx imagetools inspect python:3.12.N-slim-trixie     (the "Digest:" line)
# and replace both the tag and the digest in BASE_IMAGE below. Update from time to time to take in the base image's
# Python and security fixes.
ARG BASE_IMAGE=python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
FROM ${BASE_IMAGE}

# Extras of pyproject.toml to install, separated by commas (empty = none), and where torch is taken from.
ARG EXTRAS=
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HOME=/tmp

# Copy only what the build needs (.dockerignore is an allow-list as well).
COPY pyproject.toml README.md LICENSE NOTICE /tmp/assay-src/
COPY kbi /tmp/assay-src/kbi

# The dependencies are installed at the versions on PyPI at build time (within the bounds in pyproject.toml).
# `docker run --rm --entrypoint pip assay-local list` shows what was installed. When an extra needs torch (hf or torch)
# it is installed first, from TORCH_INDEX_URL only; a torch already in the base image that satisfies the bound is kept.
RUN case ",${EXTRAS}," in *[!A-Za-z,]*) echo "EXTRAS takes names of extras separated by commas: ${EXTRAS}" >&2; exit 2;; esac \
 && case ",${EXTRAS}," in *,hf,*|*,torch,*) pip install --index-url "${TORCH_INDEX_URL}" "torch>=2.14";; esac \
 && pip install "/tmp/assay-src${EXTRAS:+[${EXTRAS}]}" \
 && rm -rf /tmp/assay-src \
 && groupadd --gid 10001 assay \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin assay \
 && mkdir -p /in /out \
 && assay --version

USER 10001:10001
WORKDIR /out
ENTRYPOINT ["assay"]
CMD ["--help"]

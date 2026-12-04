# Image for running Assay in a closed container (build it at the top of the repository).
#
#   docker build -t assay-local .
#   scripts/assay-docker --in ./assay-tutorial --out ./reports -- files /in/assay-tutorial/base ...
#
# - Only the required dependencies (numpy and picklescan) are installed. The optional ones (torch, transformers,
#   gguf and so on) are not.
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
# and replace both the tag and the digest in FROM below. Update from time to time to take in the base image's
# Python and security fixes.
FROM python:3.12.16-slim-trixie@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    HOME=/tmp

# Copy only what the build needs (.dockerignore is an allow-list as well).
COPY pyproject.toml README.md LICENSE NOTICE /tmp/assay-src/
COPY kbi /tmp/assay-src/kbi

# numpy and picklescan are installed at the versions on PyPI at build time (satisfying the lower bounds in
# pyproject.toml). `docker run --rm --entrypoint pip assay-local list` shows what was installed.
RUN pip install /tmp/assay-src \
 && rm -rf /tmp/assay-src \
 && groupadd --gid 10001 assay \
 && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin assay \
 && mkdir -p /in /out \
 && assay --version

USER 10001:10001
WORKDIR /out
ENTRYPOINT ["assay"]
CMD ["--help"]

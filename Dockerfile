# syntax=docker/dockerfile:1.7
# Companion Artifact Container for:
#   "Abstraction Is Dead. Long Live Abstraction. Systems Design in the Demarcene"
#
# Standard public build (pulls pinned demarca v0.2.0 from GitHub):
#   docker build -t demarcene-artifact .
#
# Local/offline build with a sibling demarca checkout:
#   docker build --build-context demarca_src=../demarca -t demarcene-artifact .
#
# Run fast deterministic verification (no LLM API key required):
#   docker run --rm demarcene-artifact
#
# Optional Linux FUSE + Landlock mode (for E1 SpecFS & E6 OmegaBox live mounts):
#   docker run --rm -it --device /dev/fuse --cap-add SYS_ADMIN demarcene-artifact bash

FROM scratch AS demarca_src

FROM ubuntu:24.04

ARG TARGETARCH
ARG GO_VERSION="1.23.6"
ARG DEMARCA_GIT_URL="https://github.com/demarca-lang/demarca"
ARG DEMARCA_TAG="v0.2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    GOPATH=/home/artifact/go \
    VIRTUAL_ENV=/opt/venv \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:/usr/local/cargo/bin:/usr/local/go/bin:/usr/local/bin:${PATH}"

# 1. System toolchains & libraries (GCC, FUSE3 headers, Python 3, strace, jq)
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential \
      ca-certificates \
      curl \
      fuse3 \
      gcc \
      git \
      jq \
      libfuse3-dev \
      pkg-config \
      python3 \
      python3-dev \
      python3-pip \
      python3-venv \
      strace \
    && rm -rf /var/lib/apt/lists/*

# 2. Go toolchain (multi-arch: amd64 / arm64)
RUN set -eux; \
    arch="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    curl -fsSL "https://go.dev/dl/go${GO_VERSION}.linux-${arch}.tar.gz" -o /tmp/go.tgz; \
    tar -C /usr/local -xzf /tmp/go.tgz; \
    rm -f /tmp/go.tgz; \
    go version

# 3. Rust stable toolchain (shared in /usr/local)
RUN set -eux; \
    curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable; \
    chmod -R a+rX "${RUSTUP_HOME}" "${CARGO_HOME}"; \
    rustc --version; \
    cargo --version

# 4. Python environment (Z3 SMT solver, pytest, PyYAML)
RUN python3 -m venv "${VIRTUAL_ENV}" \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir --upgrade pip \
    && "${VIRTUAL_ENV}/bin/pip" install --no-cache-dir \
         pytest==8.3.4 \
         PyYAML==6.0.2 \
         z3-solver==4.13.4.0

# 5. Install pinned `demarca` compiler (v0.2.0 from https://github.com/demarca-lang/demarca,
#    or from optional `--build-context demarca_src=../demarca`)
RUN --mount=type=bind,from=demarca_src,source=/,target=/tmp/demarca_src \
    set -eux; \
    if [ -f /tmp/demarca_src/Cargo.toml ]; then \
      CARGO_TARGET_DIR=/tmp/demarca-build cargo install --path /tmp/demarca_src --locked --root /usr/local; \
    else \
      CARGO_TARGET_DIR=/tmp/demarca-build cargo install --git "${DEMARCA_GIT_URL}" --tag "${DEMARCA_TAG}" --locked --root /usr/local; \
    fi; \
    rm -rf /tmp/demarca-build; \
    chmod a+rx /usr/local/bin/demarca; \
    demarca --version || true

# 6. Non-root user for clean, reproducible execution
RUN groupadd -r artifact || true \
    && useradd -m -g artifact -s /bin/bash artifact \
    && mkdir -p /workspace /home/artifact/go /tmp/cargo-target \
    && chown -R artifact:artifact /workspace /home/artifact /tmp/cargo-target

WORKDIR /workspace
COPY --chown=artifact:artifact . /workspace
RUN chmod +x /workspace/scripts/verify_artifact.sh

USER artifact
ENV HOME=/home/artifact \
    CARGO_TARGET_DIR=/tmp/cargo-target \
    PYTHONPATH=/workspace

CMD ["bash", "scripts/verify_artifact.sh"]

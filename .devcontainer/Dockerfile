# The development box: mise, and nothing else the project needs from the system.
#
# bun is not here: mise installs it from mise.toml, into the box's own cache directory, which a warm
# checkout keeps. Installed at mise's default place in this image, it would hide it.

FROM mcr.microsoft.com/devcontainers/base:trixie

# python3: a box does not open without it; exposed ports run over it.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 \
 && rm -rf /var/lib/apt/lists/*

RUN curl -sSfL -o /usr/local/bin/mise https://github.com/jdx/mise/releases/download/v2026.12.16/mise-v2026.12.16-linux-x64 \
 && echo "18b1203efc742337a38bac69d0ad0e083ac1209c1f0f5ba63d69cce79d5cc3c5  /usr/local/bin/mise" | sha256sum -c \
 && chmod +x /usr/local/bin/mise

# mise's tools on PATH, by its shims: in a login shell, which resets PATH, and in any other.
RUN echo 'export PATH="${MISE_DATA_DIR:-$HOME/.local/share/mise}/shims:$PATH"' > /etc/profile.d/mise.sh
ENV PATH=/workspace/.ws-cache/mise/shims:$PATH

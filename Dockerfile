FROM ubuntu:22.04

LABEL author="secsilm@outlook.com"

ENV HOME="/root"
ENV TZ=Asia/Shanghai
ENV PATH="$HOME/.local/bin:${PATH}"
ENV UV_PROJECT_ENVIRONMENT="/app/.venv"
ENV UV_LINK_MODE=copy

WORKDIR /app

RUN apt update && apt install xz-utils ca-certificates curl -y --no-install-recommends && rm -rf /var/lib/apt/lists/*
COPY ./ffmpeg-git-arm64-static.tar.xz /app/ffmpeg-git-arm64-static.tar.xz
RUN tar -xvf ./ffmpeg-git-arm64-static.tar.xz && mv ./ffmpeg-git-20240629-arm64-static/ffmpeg ./ffmpeg-git-20240629-arm64-static/ffprobe /usr/local/bin/

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

COPY pyproject.toml uv.lock /app/
RUN uv sync --frozen --no-install-project --no-dev

COPY ./ /app

ENTRYPOINT ["/bin/bash", "/app/start.sh"]

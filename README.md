# Video Translator

上传一个视频，自动加上中文字幕。

## 安装

本项目使用 [uv](https://docs.astral.sh/uv/) 管理 Python 环境与依赖。

### 本地开发

1. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。
2. 从[这里](https://www.johnvansickle.com/ffmpeg/)下载 ffmpeg，如果是 M1 mac，选择 `ffmpeg-git-arm64-static.tar.xz`，并将 `ffmpeg`/`ffprobe` 放到 `PATH` 中。
3. 在项目根目录执行 `uv sync` 安装依赖（会自动创建 `.venv`）。
   - macOS 上若需使用 mlx 后端：`uv sync --extra mlx`。
4. 将 `.env.example` 重命名为 `.env`，并更新里面的 env。

### Docker

1. 从[这里](https://www.johnvansickle.com/ffmpeg/)下载 `ffmpeg-git-arm64-static.tar.xz` 放到项目根目录。
2. `docker build -t video-translator .`。

## 使用

将 `.env.example` 重命名为 `.env`，并更新里面的 env。

通过 uv 运行：

```bash
uv run python src/main.py <video> [options]
```

或直接使用 `start.sh`：

```bash
./start.sh <video> [options]
```

```bash
usage: main.py [-h] [--lang LANG] [--todir TODIR] [--stt_model STT_MODEL] [--srt SRT] [--tgtlang TGTLANG] [--trans_model TRANS_MODEL] video

Generate and embed subtitle to the video.

positional arguments:
  video                 The video file.

options:
  -h, --help            show this help message and exit
  --lang LANG           The main language in video. (default: None)
  --todir TODIR         The result video dir. (default: /data/)
  --stt_model STT_MODEL
                        The STT model. (default: small)
  --srt SRT             The SRT file. (default: None)
  --tgtlang TGTLANG     Translate to which lang. (default: 中文)
  --trans_model TRANS_MODEL
                        The translation model. (default: gpt-4o)
```

# Video to Transcript

This project uses `openai-whisper` to convert one or more video files into text.

## What is included

- A WSL virtual environment at `.venv/`
- Whisper installed inside that environment
- `transcribe_video.py` as the main CLI
- `transcribe_video.sh` as a small wrapper that activates the venv for you

## Prerequisites

Before running this project, make sure you have:

- Python 3.10 or newer
- `pip`
- `ffmpeg`
- Git, if you want to clone the repository

This project has been tested locally with Python 3.12.3. The installed `torch` dependency requires Python 3.10 or newer.

You can check your installed versions with:

```bash
python3 --version
pip --version
ffmpeg -version
git --version
```

## Quick start

Clone the repository and open the project folder:

```bash
git clone https://github.com/snehith-ch/video_to_transcript.git
cd video_to_transcript
```

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required Python package:

```bash
pip install -r requirements.txt
```

Make the wrapper script executable:

```bash
chmod +x transcribe_video.sh
```

Run transcription on a video:

```bash
./transcribe_video.sh /path/to/video.mp4
```

For faster transcription, use the smaller Whisper model. This can finish sooner, but the transcript may be less accurate:

```bash
./transcribe_video.sh /path/to/video.mp4 --model tiny
```

For less terminal output, hide the progress display:

```bash
./transcribe_video.sh /path/to/video.mp4 --progress off
```

## Run it

Transcribe a single video and print paragraph blocks in the terminal:

```bash
./transcribe_video.sh /path/to/video.mp4
```

Save a single transcript to a specific file:

```bash
./transcribe_video.sh /path/to/video.mp4 -o transcript.txt
```

Transcribe multiple videos in one run:

```bash
./transcribe_video.sh /path/to/video1.mp4 /path/to/video2.mp4 /path/to/video3.mp4
```

Transcribe all supported videos from one folder:

```bash
./transcribe_video.sh /path/to/video_folder
```

You can also mix folders and files in one command:

```bash
./transcribe_video.sh /path/to/video_folder /path/to/extra_video.mp4
```

For multiple videos, transcripts are saved automatically into a `transcripts/` folder in this project.

Choose a custom folder for batch output:

```bash
./transcribe_video.sh /path/to/video_folder --output-dir /path/to/output_folder
```

Use a different model:

```bash
./transcribe_video.sh /path/to/video.mp4 --model small
```

## Supported folder behavior

- When you pass a folder, the tool scans that folder and processes supported video files inside it.
- It currently scans only that folder level, not nested subfolders.
- Supported video formats include `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`, `.mpg`, `.mpeg`, `.wmv`, `.flv`, `.3gp`, and `.ts`.

## Output format

- The transcript is formatted into paragraph blocks instead of one long block of text.
- The script groups nearby sentences into readable paragraphs with blank lines between them.
- Timestamps are not included in the final transcript.

## Progress indication

- By default, the script shows a live progress bar while Whisper is working.
- Use `--progress segments` to print decoded chunks as they are processed.
- Use `--progress off` if you want to hide progress output.

Examples:

```bash
./transcribe_video.sh /path/to/video.mp4 --progress bar
./transcribe_video.sh /path/to/video.mp4 --progress segments
./transcribe_video.sh /path/to/video.mp4 --progress off
```

## Notes

- The first run downloads the selected Whisper model weights.
- `ffmpeg` is already available in WSL here, which allows Whisper to read video files directly.
- For a single video, the transcript is printed to standard output, and it can also be saved if you use `-o` or `--output-dir`.
- For multiple videos, including folder input, the transcripts are saved as separate `.txt` files, one per input video.

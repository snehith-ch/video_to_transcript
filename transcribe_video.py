#!/usr/bin/env python3
from __future__ import annotations

import argparse
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
import re
import sys

import torch
import whisper

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".m4v",
    ".mpg",
    ".mpeg",
    ".wmv",
    ".flv",
    ".3gp",
    ".ts",
}
IGNORED_FILENAMES = {
    ".ds_store",
    "thumbs.db",
    "desktop.ini",
}


def resolve_progress_mode(progress_mode: str) -> bool | None:
    if progress_mode == "bar":
        return False
    if progress_mode == "segments":
        return True
    return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe one or more video files or folders with OpenAI Whisper."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Path(s) to input video file(s) or folder(s).",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Optional path to save the transcript as a text file for a single input video.",
    )
    parser.add_argument(
        "--output-dir",
        help="Optional directory to save one transcript file per input video.",
    )
    parser.add_argument(
        "--model",
        default="base",
        help="Whisper model to use (tiny, base, small, medium, large). Default: base",
    )
    parser.add_argument(
        "--language",
        help="Optional language hint such as en, hi, te, fr, etc.",
    )
    parser.add_argument(
        "--task",
        choices=("transcribe", "translate"),
        default="transcribe",
        help="Use 'translate' to translate speech to English. Default: transcribe",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. Default: auto",
    )
    parser.add_argument(
        "--progress",
        choices=("bar", "segments", "off"),
        default="bar",
        help="Progress display: 'bar' shows a progress bar, 'segments' prints decoded chunks, 'off' hides progress. Default: bar",
    )
    return parser


def resolve_device(requested_device: str) -> str:
    if requested_device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested_device


def should_ignore_path(path: Path) -> bool:
    name = path.name
    lower_name = name.lower()
    return name.startswith(".") or name.startswith("._") or lower_name in IGNORED_FILENAMES


def is_supported_video(path: Path) -> bool:
    return (
        path.is_file()
        and not should_ignore_path(path)
        and path.suffix.lower() in VIDEO_EXTENSIONS
    )


def expand_input_path(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path] if is_supported_video(input_path) else []

    if input_path.is_dir():
        return [
            path.resolve()
            for path in sorted(input_path.iterdir())
            if is_supported_video(path)
        ]

    return []


def resolve_video_inputs(raw_inputs: list[str], parser: argparse.ArgumentParser) -> list[Path]:
    resolved_inputs = [Path(value).expanduser().resolve() for value in raw_inputs]
    missing_paths = [path for path in resolved_inputs if not path.exists()]
    if missing_paths:
        parser.error(f"Input path not found: {missing_paths[0]}")

    video_paths: list[Path] = []
    seen_paths: set[Path] = set()

    for input_path in resolved_inputs:
        expanded_paths = expand_input_path(input_path)
        if input_path.is_file() and not expanded_paths:
            parser.error(
                f"Unsupported video file format: {input_path}. Supported formats: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            )
        if input_path.is_dir() and not expanded_paths:
            parser.error(
                f"No supported video files were found in folder: {input_path}"
            )

        for video_path in expanded_paths:
            if video_path not in seen_paths:
                seen_paths.add(video_path)
                video_paths.append(video_path)

    return video_paths


def format_paragraph_blocks(
    raw_text: str,
    max_sentences: int = 3,
    max_chars: int = 450,
) -> str:
    text = re.sub(r"\s+", " ", raw_text).strip()
    if not text:
        return ""

    sentences = [
        chunk.strip()
        for chunk in re.split(r"(?<=[.!?])\s+", text)
        if chunk.strip()
    ]

    if len(sentences) <= 1:
        words = text.split()
        fallback_blocks = [
            " ".join(words[index : index + 60])
            for index in range(0, len(words), 60)
        ]
        return "\n\n".join(fallback_blocks)

    paragraphs: list[str] = []
    current: list[str] = []
    current_length = 0

    for sentence in sentences:
        sentence_length = len(sentence) + (1 if current else 0)
        should_break = current and (
            len(current) >= max_sentences
            or current_length + sentence_length > max_chars
        )
        if should_break:
            paragraphs.append(" ".join(current))
            current = []
            current_length = 0

        current.append(sentence)
        current_length += sentence_length

    if current:
        paragraphs.append(" ".join(current))

    return "\n\n".join(paragraphs)


def write_transcript(output_path: Path, transcript: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(transcript + "\n", encoding="utf-8")


def build_output_path(video_path: Path, output_dir: Path, used_names: set[str]) -> Path:
    base_name = video_path.stem
    candidate_name = f"{base_name}.txt"
    counter = 2

    while candidate_name in used_names:
        candidate_name = f"{base_name}_{counter}.txt"
        counter += 1

    used_names.add(candidate_name)
    return output_dir / candidate_name


def transcribe_single_video(
    model: whisper.Whisper,
    video_path: Path,
    transcribe_options: dict[str, object],
    verbose_mode: bool | None,
) -> str:
    progress_context = (
        redirect_stdout(sys.stderr) if verbose_mode is not None else nullcontext()
    )
    with progress_context:
        result = model.transcribe(str(video_path), **transcribe_options)

    return format_paragraph_blocks(result["text"])


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    video_paths = resolve_video_inputs(args.inputs, parser)
    if args.output and len(video_paths) > 1:
        parser.error("--output can only be used with a single input video.")

    device = resolve_device(args.device)
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but no CUDA device is available.")

    model = whisper.load_model(args.model, device=device)

    verbose_mode = resolve_progress_mode(args.progress)
    transcribe_options: dict[str, object] = {
        "task": args.task,
        "fp16": device == "cuda",
        "verbose": verbose_mode,
    }
    if args.language:
        transcribe_options["language"] = args.language

    batch_mode = len(video_paths) > 1
    default_output_dir = Path(__file__).resolve().parent / "transcripts"
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    used_output_names: set[str] = set()
    failed_videos: list[tuple[Path, str]] = []

    for index, video_path in enumerate(video_paths, start=1):
        if batch_mode:
            print(
                f"Processing {index}/{len(video_paths)}: {video_path.name}",
                file=sys.stderr,
            )

        try:
            transcript = transcribe_single_video(
                model=model,
                video_path=video_path,
                transcribe_options=transcribe_options,
                verbose_mode=verbose_mode,
            )
        except Exception as exc:
            error_message = str(exc).strip() or exc.__class__.__name__
            if batch_mode:
                failed_videos.append((video_path, error_message))
                print(
                    f"Skipping unreadable file: {video_path.name}\n{error_message}",
                    file=sys.stderr,
                )
                continue

            print(
                f"Failed to transcribe {video_path}:\n{error_message}",
                file=sys.stderr,
            )
            return 1

        if batch_mode:
            target_dir = output_dir if output_dir is not None else default_output_dir
            output_path = build_output_path(video_path, target_dir, used_names=used_output_names)
            write_transcript(output_path, transcript)
            print(f"Transcript saved to: {output_path}", file=sys.stderr)
            continue

        if args.output:
            output_path = Path(args.output).expanduser().resolve()
            write_transcript(output_path, transcript)
            print(f"Transcript saved to: {output_path}", file=sys.stderr)
        elif output_dir is not None:
            output_path = build_output_path(video_path, output_dir, used_names=used_output_names)
            write_transcript(output_path, transcript)
            print(f"Transcript saved to: {output_path}", file=sys.stderr)

        print(transcript)

    if batch_mode:
        final_dir = output_dir if output_dir is not None else default_output_dir
        print(f"All transcripts saved in: {final_dir}", file=sys.stderr)
        if failed_videos:
            print(
                f"Completed with {len(failed_videos)} skipped file(s).",
                file=sys.stderr,
            )
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

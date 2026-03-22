"""
Download curated YouTube basketball videos into trainedvideo/.

Usage:
    python download_youtube_dataset.py
    python download_youtube_dataset.py --limit 2
    python download_youtube_dataset.py --output raw_youtube_videos

This script expects yt-dlp to be installed:
    pip install yt-dlp
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_sources(manifest_path: Path):
    with open(manifest_path, "r", encoding="utf-8") as file:
        return json.load(file)


def sanitize_name(text: str) -> str:
    keep = []
    for char in text:
        if char.isalnum() or char in (" ", "-", "_"):
            keep.append(char)
    compact = "".join(keep).strip().replace(" ", "_")
    return compact[:120] or "video"


def download_video(url: str, output_dir: Path, title: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    filename_template = str(output_dir / f"{sanitize_name(title)}.%(ext)s")
    command = [
        sys.executable,
        "-m",
        "yt_dlp",
        "-f",
        "mp4/bestvideo+bestaudio/best",
        "--merge-output-format",
        "mp4",
        "-o",
        filename_template,
        url,
    ]
    return subprocess.run(command, check=False)


def main():
    parser = argparse.ArgumentParser(description="Download curated YouTube basketball videos")
    parser.add_argument(
        "--manifest",
        default="youtube_training_sources.json",
        help="Path to the JSON manifest of YouTube sources",
    )
    parser.add_argument(
        "--output",
        default="trainedvideo/youtube",
        help="Directory where downloaded videos will be stored",
    )
    parser.add_argument("--limit", type=int, default=0, help="Download only the first N entries")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    output_dir = Path(args.output)
    sources = load_sources(manifest_path)
    if args.limit > 0:
        sources = sources[: args.limit]

    if not sources:
        print("No sources found in manifest.")
        return

    failures = []
    for index, item in enumerate(sources, 1):
        print(f"[{index}/{len(sources)}] {item['title']}")
        result = download_video(item["url"], output_dir, item["title"])
        if result.returncode != 0:
            failures.append(item["url"])

    if failures:
        print("\nSome downloads failed:")
        for url in failures:
            print(f"  {url}")
        raise SystemExit(1)

    print(f"\nDownloaded {len(sources)} videos to {output_dir}")


if __name__ == "__main__":
    main()

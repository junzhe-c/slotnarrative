"""
Filter Video-ChatGPT 100K annotations for missing/corrupted videos.

Checks that each video_id has a corresponding video file that can be opened.
Outputs filtered annotations in the format expected by train_stage3_vqa.py.

Input format (VideoInstruct_Dataset.json):
    [{"video_id": "v_abc123", "q": "...", "a": "..."}, ...]

Output format (train_100k.json):
    [{"video_id": "v_abc123", "q": "...", "a": "...", "_video_path": "..."}, ...]

Usage:
    python scripts/filter_video_chatgpt.py \
        --input_json dataset/Video-ChatGPT/VideoInstruct100K.json \
        --video_dir dataset/ActivityNet_Train_Videos/activitynet_videos \
        --output_json dataset/Video-ChatGPT/annotations/train_100k.json \
        --check_readable
"""

import argparse
import json
import os
import sys
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
)


def find_video_path(video_id: str, video_dir: str, extensions=('.mp4', '.avi', '.mkv', '.webm')):
    """Try to find a video file for the given video_id."""
    # Try: video_id.ext, v_video_id.ext
    candidates = [video_id, f"v_{video_id}"]
    for name in candidates:
        for ext in extensions:
            path = os.path.join(video_dir, f"{name}{ext}")
            if os.path.exists(path):
                return path
    return None


def check_video_readable(video_path: str) -> bool:
    """Check if a video file can be opened and has frames."""
    try:
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(video_path, ctx=cpu(0))
            return len(vr) > 0
        except ImportError:
            import cv2
            cap = cv2.VideoCapture(video_path)
            ret = cap.isOpened() and cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0
            cap.release()
            return ret
    except Exception:
        return False


def parse_args():
    parser = argparse.ArgumentParser(description="Filter Video-ChatGPT annotations")
    parser.add_argument("--input_json", type=str, required=True,
                        help="Path to VideoInstruct_Dataset.json")
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Directory containing video files")
    parser.add_argument("--output_json", type=str, required=True,
                        help="Path to output filtered JSON")
    parser.add_argument("--check_readable", action="store_true",
                        help="Also verify each video can be opened (slower but catches corrupted files)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load raw annotations
    logging.info(f"Loading annotations from: {args.input_json}")
    with open(args.input_json, 'r') as f:
        raw = json.load(f)
    logging.info(f"Total raw annotations: {len(raw)}")

    # Filter
    kept = []
    missing = 0
    corrupted = 0

    for ann in tqdm(raw, desc="Filtering"):
        video_id = ann.get('video_id', ann.get('id', ''))
        question = ann.get('q', ann.get('question', ''))
        answer = ann.get('a', ann.get('answer', ''))

        if not video_id or not question or not answer:
            missing += 1
            continue

        # Find video file
        video_path = find_video_path(video_id, args.video_dir)
        if video_path is None:
            missing += 1
            continue

        # Optionally check readability
        if args.check_readable:
            if not check_video_readable(video_path):
                corrupted += 1
                continue

        kept.append({
            'video_id': video_id,
            'q': question,
            'a': answer,
        })

    # Save (dirname is '' when output_json has no path → skip makedirs)
    out_dir = os.path.dirname(args.output_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output_json, 'w') as f:
        json.dump(kept, f, indent=2)

    logging.info(f"Results:")
    logging.info(f"  Total raw:    {len(raw)}")
    logging.info(f"  Missing:      {missing}")
    logging.info(f"  Corrupted:    {corrupted}")
    logging.info(f"  Kept:         {len(kept)}")
    logging.info(f"  Saved to:     {args.output_json}")


if __name__ == "__main__":
    main()
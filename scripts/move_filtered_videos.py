"""
Move corrupted/filtered-out videos to a separate folder.

Compares the video directory against the filtered annotation JSON,
and moves any video NOT in the annotation to a separate folder.

Usage:
    python scripts/move_filtered_videos.py \
        --annotation train_100k.json \
        --video_dir /root/autodl-tmp/ActivityNet_Train_Videos_Video-ChatGPT/activitynet_videos \
        --filtered_dir /root/autodl-tmp/ActivityNet_Train_Videos_Video-ChatGPT/filtered_videos
"""

import argparse
import json
import os
import shutil
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Move filtered-out videos")
    parser.add_argument("--annotation", type=str, required=True,
                        help="Path to filtered train_100k.json")
    parser.add_argument("--video_dir", type=str, required=True,
                        help="Directory containing all video files")
    parser.add_argument("--filtered_dir", type=str, required=True,
                        help="Directory to move filtered-out videos to")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only print what would be moved, don't actually move")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load kept video_ids from annotation
    logging.info(f"Loading annotation: {args.annotation}")
    with open(args.annotation, 'r') as f:
        annotations = json.load(f)

    # Build set of valid video_ids (try both with and without v_ prefix)
    valid_ids = set()
    for ann in annotations:
        vid = ann.get('video_id', ann.get('id', ''))
        valid_ids.add(vid)
        # Also add without v_ prefix and with v_ prefix
        if vid.startswith('v_'):
            valid_ids.add(vid[2:])
        else:
            valid_ids.add(f'v_{vid}')

    logging.info(f"Valid video IDs: {len(valid_ids)}")

    # Scan video directory
    video_files = [f for f in os.listdir(args.video_dir)
                   if f.endswith(('.mp4', '.avi', '.mkv', '.webm'))]
    logging.info(f"Total video files in directory: {len(video_files)}")

    # Find files to move
    to_move = []
    for fname in video_files:
        stem = Path(fname).stem
        if stem not in valid_ids:
            to_move.append(fname)

    logging.info(f"Videos to move (not in annotation): {len(to_move)}")

    if not to_move:
        logging.info("Nothing to move. Done.")
        return

    # Move
    os.makedirs(args.filtered_dir, exist_ok=True)

    for fname in tqdm(to_move, desc="Moving" if not args.dry_run else "Would move"):
        src = os.path.join(args.video_dir, fname)
        dst = os.path.join(args.filtered_dir, fname)
        if args.dry_run:
            pass  # tqdm shows progress
        else:
            shutil.move(src, dst)

    action = "Would move" if args.dry_run else "Moved"
    logging.info(f"{action} {len(to_move)} videos to {args.filtered_dir}")
    logging.info(f"Remaining in {args.video_dir}: {len(video_files) - len(to_move)}")


if __name__ == "__main__":
    main()
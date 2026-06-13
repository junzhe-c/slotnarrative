#!/usr/bin/env python3
"""
Drop Linux page cache for video files via posix_fadvise(POSIX_FADV_DONTNEED).

Use when:
  - cgroup ``memory.current`` is dominated by ``file`` (page cache), and
  - the container forbids ``echo 3 > /proc/sys/vm/drop_caches``.

Does NOT free RAM used by running processes (anon); only hints the kernel to
evict cached file pages for the paths you scan.

Examples:
  python scripts/evict_video_page_cache.py
  python scripts/evict_video_page_cache.py /path/to/videos
  python scripts/evict_video_page_cache.py /path/to/videos --pattern '*.mp4'
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time


def _print_cgroup_file_cache() -> None:
    stat = "/sys/fs/cgroup/memory.stat"
    cur = "/sys/fs/cgroup/memory.current"
    if not os.path.isfile(stat):
        return
    try:
        with open(cur) as f:
            cur_b = int(f.read().strip())
        print(f"cgroup memory.current: {cur_b / 1024**3:.2f} GiB")
        with open(stat) as f:
            for line in f:
                if line.startswith("file "):
                    fb = int(line.split()[1])
                    print(f"cgroup memory.stat file: {fb / 1024**3:.2f} GiB")
                    break
    except OSError:
        pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "root",
        nargs="?",
        default="/root/autodl-tmp/ActivityNet_Train_Videos_Video-ChatGPT/activitynet_videos",
        help="Root directory to scan (recursive)",
    )
    p.add_argument(
        "--pattern",
        default="*.mp4",
        help="Glob pattern relative to each walk (default: *.mp4)",
    )
    args = p.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 1

    print("=== BEFORE ===")
    _print_cgroup_file_cache()

    pattern = os.path.join(root, "**", args.pattern)
    paths = glob.glob(pattern, recursive=True)
    print(f"[evict] scanning {root!r} pattern {args.pattern!r} → {len(paths)} files", flush=True)

    t0 = time.time()
    ok = err = 0
    for i, path in enumerate(paths, 1):
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            ok += 1
            if ok % 2000 == 0:
                print(f"[evict] {ok}/{len(paths)} ({time.time() - t0:.1f}s)", flush=True)
        except OSError:
            err += 1

    print(f"[evict] done: {ok} ok, {err} errors, {time.time() - t0:.1f}s", flush=True)
    print("=== AFTER ===")
    _print_cgroup_file_cache()
    return 0 if err == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())

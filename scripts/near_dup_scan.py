#!/usr/bin/env python3
"""near_dup_scan.py — perceptual near-duplicate detection for chart images.

Computes a 256-bit difference hash (dHash) per image and flags pairs with a
Hamming distance at or below the threshold. Exact byte duplicates are already
covered by scripts/verify_dataset.py (SHA-256); this catches visual
near-duplicates (e.g. the same chart rendered twice with tiny differences).

Usage:
    python3 scripts/near_dup_scan.py [--outdir ...] [--threshold 10]
Prints flagged pairs sorted by distance. Exit 0 = none found, 2 = found some.
"""
import argparse
import os
import sys
from PIL import Image


def dhash(path, size=16):
    im = Image.open(path).convert("L").resize((size + 1, size), Image.LANCZOS)
    px = list(im.getdata())
    bits = 0
    for y in range(size):
        row = y * (size + 1)
        for x in range(size):
            bits = (bits << 1) | (1 if px[row + x] > px[row + x + 1] else 0)
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.expanduser("~/workspace/chartqa_dataset"))
    ap.add_argument("--threshold", type=int, default=10)
    args = ap.parse_args()
    imgdir = os.path.join(args.outdir, "images")
    files = sorted(f for f in os.listdir(imgdir) if f.endswith(".png"))
    print(f"hashing {len(files)} images...")
    hashes = [(f, dhash(os.path.join(imgdir, f))) for f in files]

    flagged = []
    n = len(hashes)
    for i in range(n):
        fi, hi = hashes[i]
        for j in range(i + 1, n):
            fj, hj = hashes[j]
            dist = (hi ^ hj).bit_count()
            if dist <= args.threshold:
                flagged.append((dist, fi, fj))
    flagged.sort()
    print(f"pairs with Hamming distance <= {args.threshold}: {len(flagged)}")
    for dist, fi, fj in flagged[:50]:
        print(f"  dist={dist:3d}  {fi}  {fj}")
    return 2 if flagged else 0


if __name__ == "__main__":
    sys.exit(main())

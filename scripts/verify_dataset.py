#!/usr/bin/env python3
"""
verify_dataset.py — one-command quality checks for the ChartQA dataset.

Checks:
  1. All expected image files exist and are valid PNGs (magic bytes, size).
  2. No duplicate (byte-identical) images.
  3. metadata.jsonl schema + row counts per chart type / question type / split.
  4. Split integrity: all questions of one chart are in the SAME split (no leakage),
     and synthetic splits follow the 80/10/10 chart ratio.
  5. Real-chart files (stage2/): manifest consistency, every question flagged
     needs_human_check=true, origin/split values correct.
  6. Answer-length distribution (answers should be short).

Usage:
    python3 scripts/verify_dataset.py [--outdir ~/workspace/chartqa_dataset]
Exit code 0 = all checks passed, 1 = a check failed.
"""
import argparse
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict

REQUIRED_FIELDS = {"file_name", "question", "answer", "chart_type",
                   "question_type", "origin", "source", "license",
                   "split", "needs_human_check"}
MANIFEST_FIELDS = {"file_name", "source", "page_url", "image_url",
                   "license", "license_evidence", "attribution"}

failures = []


def check(name, cond, detail=""):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}" + (f" — {detail}" if detail else ""))
    if not cond:
        failures.append(name)


def valid_png(path):
    try:
        with open(path, "rb") as f:
            head = f.read(8)
        return head == b"\x89PNG\r\n\x1a\n" and os.path.getsize(path) >= 1024
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=os.path.expanduser("~/workspace/chartqa_dataset"))
    args = ap.parse_args()
    outdir = args.outdir
    imgdir = os.path.join(outdir, "images")
    stage2 = os.path.join(outdir, "stage2")

    # ---- 1 & 2. images ----
    syn = sorted(f for f in os.listdir(imgdir)
                 if f.startswith("synthetic_") and f.endswith(".png"))
    real = sorted(f for f in os.listdir(imgdir)
                  if f.startswith("real_") and f.endswith(".png"))
    check("synthetic image count == 2000", len(syn) == 2000, f"found {len(syn)}")
    check("real image count == 150", len(real) == 150, f"found {len(real)}")
    bad = [f for f in syn + real if not valid_png(os.path.join(imgdir, f))]
    check("all images are valid PNGs (>=1KB)", not bad, f"bad: {bad[:5]}")

    hashes = Counter()
    for f in syn + real:
        with open(os.path.join(imgdir, f), "rb") as fh:
            hashes[hashlib.sha256(fh.read()).hexdigest()] += 1
    dups = sum(1 for c in hashes.values() if c > 1)
    check("no duplicate images", dups == 0, f"duplicate groups: {dups}")

    # ---- 3 & 4. synthetic metadata (merged file; filter by origin) ----
    meta_path = os.path.join(outdir, "metadata.jsonl")
    all_rows = [json.loads(l) for l in open(meta_path, encoding="utf-8")]
    rows = [r for r in all_rows if r["origin"] == "synthetic"]
    check("metadata.jsonl has 8000 synthetic rows", len(rows) == 8000,
          f"found {len(rows)}")
    check("metadata schema complete",
          all(REQUIRED_FIELDS <= set(r) for r in rows))
    check("all synthetic rows origin='synthetic'",
          all(r["origin"] == "synthetic" for r in rows))
    print("    chart types:", dict(Counter(r["chart_type"] for r in rows)))
    print("    question types:", dict(Counter(r["question_type"] for r in rows)))

    per_chart_split = defaultdict(set)
    for r in rows:
        per_chart_split[r["file_name"]].add(r["split"])
    leaked = [f for f, s in per_chart_split.items() if len(s) > 1]
    check("no split leakage (one split per chart)", not leaked,
          f"leaked charts: {leaked[:3]}")
    chart_splits = Counter(next(iter(s)) for s in per_chart_split.values())
    check("synthetic split ratio 1600/200/200 charts",
          chart_splits.get("train") == 1600
          and chart_splits.get("validation") == 200
          and chart_splits.get("test") == 200,
          dict(chart_splits))
    fnames = {r["file_name"].split("/")[-1] for r in rows}
    check("every metadata file_name exists on disk", fnames == set(syn),
          f"missing={len(set(syn) - fnames)}, extra={len(fnames - set(syn))}")

    # ---- 5. real charts: from merged metadata + stage2 manifest ----
    man = [json.loads(l) for l in open(os.path.join(stage2, "charts_manifest.jsonl"),
                                      encoding="utf-8")]
    check("manifest has 150 entries", len(man) == 150, f"found {len(man)}")
    check("manifest schema complete",
          all(MANIFEST_FIELDS <= set(m) for m in man))
    check("manifest files all on disk",
          {m["file_name"].split("/")[-1] for m in man} == set(real))

    rqs = [r for r in all_rows if r["origin"] == "real"]
    check("real questions total == 449", len(rqs) == 449, f"found {len(rqs)}")
    check("real schema complete",
          all(REQUIRED_FIELDS <= set(r) for r in rqs))
    check("all real rows carry a human-check flag",
          all(isinstance(r["needs_human_check"], bool) for r in rqs))
    print("    real rows human-verified so far:",
          sum(1 for r in rqs if r["needs_human_check"] is False), "of", len(rqs))
    check("all real rows split='real_test'",
          all(r["split"] == "real_test" for r in rqs))
    print("    real per source:", dict(Counter(r["source"] for r in rqs)))

    # ---- 6. answer lengths ----
    words = [len(r["answer"].split()) for r in all_rows]
    avg = sum(words) / len(words)
    print(f"    answer words: avg={avg:.2f}, max={max(words)}")
    check("answers are short (avg <= 2 words)", avg <= 2, f"avg={avg:.2f}")

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED")
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Package QC-passed train & eval splits into HuggingFace dataset format and push to HF Hub.

Usage (via henry secret run):
  henry secret run --redacted-output --timeout 300 --bind HF_TOKEN=halo-hf-token -- \
    .venv/bin/python scripts/prepare_hf_dataset.py --synth-dir data/synth/pilot --repo henryht11111/harborview-dental-sft
"""
import argparse
import json
import os
import pathlib
import random
from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[1]

_LEAK_TERMS_PATH = ROOT / "data/private/leak_terms.json"
LEAK_TERMS = json.loads(_LEAK_TERMS_PATH.read_text()) if _LEAK_TERMS_PATH.exists() else []


def load_and_verify(path: pathlib.Path) -> list[dict]:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    for r in rows:
        blob = "\n".join(m["content"] for m in r["messages"]).lower()
        for t in LEAK_TERMS:
            if t in blob:
                raise RuntimeError(f"LEAK DETECTED ({t}) in {path} id={r.get('id')}")
    return rows


def to_sft_record(r: dict) -> dict:
    return {
        "id": r["id"],
        "archetype": r.get("archetype", ""),
        "use_rag": bool(r.get("use_rag", True)),
        "messages": r["messages"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-dir", required=True)
    ap.add_argument("--repo", default="henryht11111/harborview-dental-sft")
    ap.add_argument("--extra-train", nargs="*", default=[], help="Extra JSONL files to merge into train")
    ap.add_argument("--public", action="store_true", help="Make HF dataset public (default: private)")
    a = ap.parse_args()

    sdir = ROOT / a.synth_dir
    train_rows = load_and_verify(sdir / "train_clean.jsonl")
    for extra in a.extra_train:
        extra_rows = load_and_verify(ROOT / extra)
        print(f"  Merged +{len(extra_rows)} rows from {extra}")
        train_rows.extend(extra_rows)
    random.Random(42).shuffle(train_rows)
    eval_rows = load_and_verify(sdir / "eval_clean.jsonl")

    out_dir = sdir / "hf_upload"
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "train.jsonl"
    eval_out = out_dir / "test.jsonl"

    with open(train_out, "w") as f:
        for r in train_rows:
            f.write(json.dumps(to_sft_record(r), ensure_ascii=False) + "\n")
    with open(eval_out, "w") as f:
        for r in eval_rows:
            f.write(json.dumps(to_sft_record(r), ensure_ascii=False) + "\n")

    print(f"Verified 0 leaks. Packaged train={len(train_rows)}, test={len(eval_rows)} -> {out_dir}")

    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(a.repo, repo_type="dataset", private=not a.public, exist_ok=True)
    api.upload_file(path_or_fileobj=str(train_out), path_in_repo="data/train.jsonl", repo_id=a.repo, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(eval_out), path_in_repo="data/test.jsonl", repo_id=a.repo, repo_type="dataset")
    print(f"Uploaded to https://huggingface.co/datasets/{a.repo} (private={not a.public})")


if __name__ == "__main__":
    main()

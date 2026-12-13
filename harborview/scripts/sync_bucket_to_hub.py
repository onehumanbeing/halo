#!/usr/bin/env python3
"""Download a saved LoRA checkpoint from our HF Storage Bucket and upload it to a HF Model repo.

Usage:
  henry secret run --redacted-output --timeout 300 --bind HF_TOKEN=halo-hf-token -- \
    .venv/bin/python scripts/sync_bucket_to_hub.py \
      --bucket henryht11111/halo-runs \
      --prefix train-qwen3.5-9b-lora-v1/checkpoint-102 \
      --repo henryht11111/harborview-qwen35-9b-lora-s42
"""
import argparse
import os
import pathlib
import tempfile
from huggingface_hub import HfApi

KEEP_FILES = {
    "adapter_config.json",
    "adapter_model.safetensors",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "README.md",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="henryht11111/halo-runs")
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--public", action="store_true")
    a = ap.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    files = [f for f in api.list_bucket_tree(a.bucket, prefix=a.prefix, recursive=True) if hasattr(f, "size")]
    if not files:
        raise RuntimeError(f"No files found in bucket {a.bucket} under {a.prefix}")

    api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        downloads = []
        for f in files:
            name = pathlib.Path(f.path).name
            if name in KEEP_FILES:
                downloads.append((f.path, str(pathlib.Path(td) / name)))
        print(f"Downloading {len(downloads)} files from {a.bucket}/{a.prefix}...")
        api.download_bucket_files(a.bucket, files=downloads)
        print(f"Uploading folder to https://huggingface.co/{a.repo}...")
        api.upload_folder(folder_path=td, repo_id=a.repo, repo_type="model")
    print(f"Done: https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()

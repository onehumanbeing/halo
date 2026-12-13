#!/usr/bin/env python3
"""Deploy the Harborview Dental Group Private Demo end-to-end:
  1. Modal serverless L40S dual-model backend (`demo/modal_serve_demo.py`, scales to $0 when idle)
  2. PRIVATE Hugging Face Space (`henryht11111/harborview-rbac-demo`, free CPU tier, live White Circle badges)
"""
import os
import pathlib
import re
import subprocess
from huggingface_hub import HfApi

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPACE_ID = "henryht11111/harborview-rbac-demo"
LORA_ID = os.environ.get("HARBORVIEW_LORA_ID", "henryht11111/harborview-qwen35-9b-smpo-v6")


def main():
    hf_token = os.environ["HF_TOKEN"]
    wc_key = os.environ["WHITECIRCLE_API_KEY"]

    # 1. Create/update Modal secret & deploy serverless backend
    print("1) Updating Modal secret halo-demo-secrets...")
    subprocess.run(
        [
            str(ROOT / "tools/modal.sh"), "secret", "create", "halo-demo-secrets",
            f"HF_TOKEN={hf_token}",
            f"HARBORVIEW_LORA_ID={LORA_ID}",
            "--force",
        ],
        check=True,
        cwd=str(ROOT),
    )

    print("2) Deploying Modal serverless L40S backend...")
    dep = subprocess.run(
        [str(ROOT / "tools/modal.sh"), "deploy", "demo/modal_serve_demo.py"],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT),
    )
    print(dep.stdout)
    # Join wrapped lines around modal.run URLs
    joined = re.sub(r"\n\s*", "", dep.stdout + "\n" + dep.stderr)
    m = re.search(r"https://[a-zA-Z0-9._-]+modal\.run", joined)
    if not m:
        raise RuntimeError(f"Could not find Modal endpoint URL in output:\n{dep.stdout}\n{dep.stderr}")
    modal_url = m.group(0).strip()
    print(f"Live Modal compare URL: {modal_url}")

    # 2. Create PRIVATE HF Space & upload app + KB
    print(f"3) Creating/updating PRIVATE Hugging Face Space: {SPACE_ID}...")
    api = HfApi(token=hf_token)
    api.create_repo(
        repo_id=SPACE_ID,
        repo_type="space",
        space_sdk="gradio",
        private=True,
        exist_ok=True,
    )
    api.add_space_secret(repo_id=SPACE_ID, key="MODAL_COMPARE_URL", value=modal_url)
    api.add_space_secret(repo_id=SPACE_ID, key="WHITECIRCLE_API_KEY", value=wc_key)
    api.add_space_secret(repo_id=SPACE_ID, key="WHITECIRCLE_ENV_ID", value="f6c14479-49b8-4633-8066-d093eaf1573a")

    api.upload_folder(
        folder_path=str(ROOT / "demo/hf_space_v2"),
        repo_id=SPACE_ID,
        repo_type="space",
        commit_message=f"Demo v4: Clinical Healthcare Teal UI + Lucide icons + v6 flagship fix ({LORA_ID})",
    )
    print(f"Done! Private HF Space live at: https://huggingface.co/spaces/{SPACE_ID}")


if __name__ == "__main__":
    main()

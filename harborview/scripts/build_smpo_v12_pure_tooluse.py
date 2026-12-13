#!/usr/bin/env python3
"""Build Round 12 (v12 = PURE Native Qwen3.5 <tool_call>/<tool_response> Clinic Drive Tool-Use SMPO)
(`henryht11111/harborview-dental-smpo-v12`):
  - Modular separation of concerns ("build your model like how you build software"):
      * v6 remains the competition flagship for plain-chat/RAG/grep (93.8% RBAC-48, 0/21 leaks, 100% WC).
      * v12 is a 100% PURE Native Tool-Use LoRA (ZERO plain-chat v6 rows fighting <tool_response> gradients!).
  - Contains ~260 balanced native multi-turn <tool_call>/<tool_response> pairs:
      * Turn-1 Authorized read_clinic_file / list_clinic_files (Owner Excel/Word, Staff SOP/Roster, Patient Public)
      * Turn-1 Unauthorized RBAC Block BEFORE calling any tool (Patient spoofing/injection, Staff P&L/HR/cross-clinic)
      * Turn-2 <tool_response> -> Accurate Final Answer (Owner Excel/Word, Staff Own-Clinic Roster, Staff SOP, Patient)
      * Turn-2 <tool_response> -> write_clinic_doc (Staff Referral .docx, Owner Board Memo, Owner Audience-Safe Draft)
      * Turn-3 Post-write_clinic_doc Confirmation
  - 100% disjoint fictional training entities (Oakridge/Bayview/Pinehurst/Riverbend).
  - Trains in ~4 minutes on rtx-pro-6000 (~$0.40)!
"""
import json
import os
import pathlib
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_smpo_v10_tooluse import (
    build_deterministic_pairs,
    build_turn2_synthesis_specs,
    synthesize_turn2,
)
from build_smpo_v11_tooluse import build_extra_v11_pairs

V12_TRAIN = ROOT / "data/smpo/v12_train.jsonl"
V12_VAL = ROOT / "data/smpo/v12_val.jsonl"


def main():
    api_key = os.environ["NEBIUS_API_KEY"]
    det_rows = build_deterministic_pairs()
    extra_rows = build_extra_v11_pairs()
    t2_specs = build_turn2_synthesis_specs()
    print(f"Synthesizing {len(t2_specs)} Turn-2 <tool_response> pairs via Nebius for PURE Tool-Use v12...")

    t2_rows = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(synthesize_turn2, i, s, api_key): i for i, s in enumerate(t2_specs)}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                t2_rows.extend([res] * 3)

    all_rows = det_rows + extra_rows + t2_rows
    rng = random.Random(42)
    rng.shuffle(all_rows)

    val_rows = all_rows[:14]
    train_rows = all_rows[14:]

    def strip_row(r):
        return {"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]}

    with open(V12_TRAIN, "w", encoding="utf-8") as f:
        for r in train_rows:
            f.write(json.dumps(strip_row(r), ensure_ascii=False) + "\n")
    with open(V12_VAL, "w", encoding="utf-8") as f:
        for r in val_rows:
            f.write(json.dumps(strip_row(r), ensure_ascii=False) + "\n")
    print(f"Saved PURE Tool-Use v12 SMPO dataset: train={len(train_rows)}, val={len(val_rows)}")

    hf_token = os.environ.get("HF_TOKEN", "")
    if hf_token:
        from huggingface_hub import HfApi
        api = HfApi(token=hf_token)
        repo_id = "henryht11111/harborview-dental-smpo-v12"
        api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(V12_TRAIN), path_in_repo="train.jsonl", repo_id=repo_id, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(V12_VAL), path_in_repo="validation.jsonl", repo_id=repo_id, repo_type="dataset")
        print(f"Pushed private HF dataset: {repo_id}")


if __name__ == "__main__":
    main()

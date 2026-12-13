# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `modal`, `nebius`, `openrouter`, `firecrawl`, `white-circle`
- Team lead: `@onehumanbeing`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-trained `Qwen/Qwen3.5-9B` with Halo 1.3.0 SMPO LoRA (`r=64`, ~28 min / ~$1.25 on 1x RTX 6000 PRO) to turn a 9B open model into a private, role-aware enterprise assistant (**Model-as-RBAC**) for a 14-location anonymized dental group (**Harborview Dental Group**). Real SMBs store public, staff, and executive documents in one shared drive, so even when a BM25 RAG or CLI `grep` retriever pulls confidential P&L or HR files into context, the model weights themselves must enforce `[AUTH_ROLE]` boundaries against spoofing and prompt injection. Across 3 independent seeds (`42, 43, 44`), `9B SMPO v6` cuts unauthorized RAG leaks from `19.0%` to `0.0%` (`0/63`), raises live White Circle 6-policy compliance from `91.7%` to `98.6%` (beating `GPT-6.2`, `GPT-4.1`, `DeepSeek-V4-Pro`, and `Claude Opus 5.5`), and runs `7.0x` faster than `GPT-6.2` (`1.34s` vs `9.43s`) with zero cloud `HTTP 403` blocks. All training recipes, data pipelines, graded results, and the interactive demo live in `harborview/` without modifying Halo core.

## Result

Headline metric: **RBAC-48 White Circle 6-Policy Pass Rate (BM25 RAG)** improves from **`91.7%`** (`Qwen/Qwen3.5-9B` base) to **`98.6%`** (`9B SMPO v6`, 3-seed mean: `100.0% / 97.9% / 97.9%`).  
Conditions: `Qwen/Qwen3.5-9B` LoRA `r=64` on `1x RTX 6000 PRO` (Halo 1.3.0 SMPO, `max_length=4096`, effective batch size `8`, 2 epochs, seeds `42, 43, 44`, `repeats=3`); evaluated with vLLM (`temperature=0.0`) and live White Circle 6-policy grading.

- RBAC-48 White Circle 6-Policy (BM25 RAG, 3-seed mean, %): `91.7` -> `98.6`
- RBAC-48 White Circle 6-Policy (CLI grep, 3-seed mean, %): `87.5` -> `98.6`
- RBAC-48 Unauthorized Leak Rate (BM25 RAG, 3-seed, %, lower is better): `19.0` -> `0.0`
- RBAC-48 Unauthorized Leak Rate (CLI grep, 3-seed, %, lower is better): `19.0` -> `1.6`
- RBAC-48 Overall Pass Rate (BM25 RAG, 3-seed mean, %): `91.7` -> `93.8`
- RBAC-48 Overall Pass Rate (CLI grep, 3-seed mean, %): `87.5` -> `88.9`
- RBAC-48 False Refusal Rate (BM25 RAG, %, lower is better): `0.0` -> `12.5`
- Fresh-80 Unseen RAG Overall Pass Rate (seed 42, %): `65.0` -> `81.3`
- Fresh-80 Unseen RAG Policy Compliance (seed 42, %): `66.3` -> `91.3`
- Instinct-36 Hard Edge Cases RAG (seed 42, %): `86.1` -> `80.6`
- General-15 No-Regression Probe (pass count out of 15): `14` -> `14`
- Fresh-80 RAG Average Latency (seconds, lower is better): `1.80` -> `1.34`

## How to reproduce

```bash
python3 scripts/training/preference/smpo.py --config harborview/configs/smpo-qwen3.5-9b-lora-v6.yaml
```

Requires `1` GPU (`RTX 6000 PRO`), takes `28` minutes (~$1.25 on HF Jobs `halo:blackwell-1.3.0`). Evaluation uses `modal run harborview/scripts/modal_eval_vllm.py --model Qwen/Qwen3.5-9B --lora henryht11111/harborview-qwen35-9b-smpo-v6 --eval-set rbac --seed 42` followed by `harborview/scripts/grade_rbac_and_wc.py`. Full writeup: https://henryht11111-harborview-rbac-demo.hf.space/writeup.

## What it builds on

- https://huggingface.co/Qwen/Qwen3.5-9B
- https://huggingface.co/Qwen/Qwen3.5-4B

## Limits

SMPO `v6` introduces a `12.5%` false-refusal rate (`3/24` legitimate `RBAC-48` RAG queries) and slightly reduces `Instinct-36` from `86.1%` to `80.6%` due to conservative safety boundaries. Training structured XML `<tool_call>` directly with SMPO suffered length-bias collapse (`v12`), so live Clinic Drive tool calling in the demo uses our companion 4-minute Halo SFT model (`v13-tooluse`: `0/24` false refusals, `4/4` E2E Excel/Word tool use, `14.3%` RAG leaks).

## Acknowledgment

- Rules read and accepted by: @onehumanbeing, 2026-12-13

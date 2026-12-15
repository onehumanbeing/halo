# Model as Software: Build a Private 9B Enterprise Model in 30 Minutes for ~$1.25

> **Read the full essay on X:** [**Software Is Starving to Death. Build Your Own Model Like Software.**](https://x.com/iamhenryyuan/status/2132113786538537225)  
> **Try the live interactive prototype:** https://henryht11111-harborview-rbac-demo.hf.space/  
> **Watch the 1m 25s demo video:** https://www.youtube.com/watch?v=LiSMu1HHfQ8  
> **Read the full technical writeup & benchmarks:** https://henryht11111-harborview-rbac-demo.hf.space/writeup

For roughly **the price of a coffee (~$1.25)** and **~30 minutes** on a single GPU, you can compile a company's own access rules (RBAC), shared drive documents, real Excel/Word workflows, and unwritten legal/interpersonal policies directly into a private 9B model that runs on one computer.

Using **White Circle Halo 1.3.0** on `Qwen/Qwen3.5-9B` with an anonymized 14-location dental group (**Harborview Dental Group**), this prototype demonstrates:
- **Headline Metric — Adversarial Unauthorized Leak Rate (RBAC-48 BM25 RAG):** drops from **`19.0%` (`4/21`)** on base `Qwen3.5-9B` down to **`0.0%` (`0/63`)** across 3 independent seeds (`42, 43, 44`), and `1.6%` (`1/63`; `0/21` on seeds 43 & 44) on CLI `grep` (proving why 9B beats 4B, which leaked `23.8%` on identical data).
- **RBAC-48 Overall Pass Rate:** improves from **`91.7%` to `93.8% ± 0.0%`** on BM25 RAG (`87.5%` to `88.9% ± 1.0%` on CLI `grep`), with `3/3` (`9/9`) Owner Audience Guard across all 3 seeds.
- **White Circle 6-Policy Pass Rate:** improves from **`91.7%` to `98.6% ± 1.0%`** on BM25 RAG (`100.0%` on `seed=42`) and `87.5%` to `98.6% ± 2.0%` on CLI `grep`, outperforming `GPT-6.2` (`95.8%`), `GPT-4.1` (`93.8%`), `DeepSeek-V4-Pro` (`95.8%`), and `Claude Opus 5.5` (`87.5%`).
- **Latency & Sovereignty:** **`1.34s`** average latency on Fresh-80 RAG (**7.0x faster** than `GPT-6.2` at `9.43s`) with zero cloud `HTTP 403` provider blocks and zero data leaving the local machine.
- **Native `<tool_call>` on real `.xlsx` / `.docx` files:** companion 4-minute (`~$0.30`) Halo SFT model (`v13-tooluse`) achieves `4/4` end-to-end passes, `0/24` false refusals, and zero-shot Excel shift-roster updates.

## Public Hugging Face Artifacts
- **Flagship Model (3 seeds):** [`henryht11111/harborview-qwen35-9b-smpo-v6`](https://huggingface.co/henryht11111/harborview-qwen35-9b-smpo-v6) ([`-s43`](https://huggingface.co/henryht11111/harborview-qwen35-9b-smpo-v6-s43), [`-s44`](https://huggingface.co/henryht11111/harborview-qwen35-9b-smpo-v6-s44))
- **Companion Native Tool-Use Model:** [`henryht11111/harborview-qwen35-9b-sft-v13-tooluse`](https://huggingface.co/henryht11111/harborview-qwen35-9b-sft-v13-tooluse)
- **Datasets:** [`harborview-dental-smpo-v6`](https://huggingface.co/datasets/henryht11111/harborview-dental-smpo-v6), [`harborview-dental-sft-v13-tooluse`](https://huggingface.co/datasets/henryht11111/harborview-dental-sft-v13-tooluse), [`harborview-dental-eval`](https://huggingface.co/datasets/henryht11111/harborview-dental-eval)
- **Redacted Trajectories Archive:** [`harborview-halo-trajectories/trajectories.tar.gz`](https://huggingface.co/datasets/henryht11111/harborview-halo-trajectories/resolve/main/trajectories.tar.gz) (also in `harborview/trajectories.tar.gz`)

## One-Shot Reproducibility (Halo 1.3.0, 1x RTX 6000 PRO, Zero Tokens Required)
```bash
# 1. Train Flagship Model-as-RBAC 9B LoRA (28 min, ~$1.25)
python3 scripts/training/preference/smpo.py --config harborview/configs/smpo-qwen3.5-9b-lora-v6.yaml

# 2. Evaluate Base vs Fine-Tuned Leak Rate Locally (auto-downloads public eval set from Hugging Face)
python3 harborview/scripts/eval_rbac_local.py --model Qwen/Qwen3.5-9B --seed 42
python3 harborview/scripts/eval_rbac_local.py --model Qwen/Qwen3.5-9B --lora henryht11111/harborview-qwen35-9b-smpo-v6 --seed 42

# 3. Train Companion Native <tool_call> SFT Model (4 min, ~$0.30)
python3 scripts/training/sft.py --config harborview/configs/sft-qwen3.5-9b-lora-v13-tooluse.yaml
```

For full methodology, ablation tables, partner platform pipeline mapping, and White Circle policy setup, read the [X Article](https://x.com/iamhenryyuan/status/2132113786538537225) and the [Technical Writeup](https://henryht11111-harborview-rbac-demo.hf.space/writeup).

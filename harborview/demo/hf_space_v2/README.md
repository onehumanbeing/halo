---
title: Harborview Dental Private AI — Model-as-RBAC Demo
emoji: 🏥
colorFrom: gray
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# Build Your Own Private Enterprise Model in 30 Minutes for ~$1.25

> **Read the full story & essay on X:** [**Software Is Starving to Death. Build Your Own Model Like Software.**](https://x.com/iamhenryyuan/status/2132113786538537225)

For roughly **the price of a coffee (~$1.25)** and **~30 minutes** on a single GPU, you can compile a company's own access rules (RBAC), shared drive files, Excel/Word workflows, and unwritten legal/interpersonal policies directly into a private 9B model that runs on one computer.

Across 3 independent seeds on an anonymized 14-location dental group (**Harborview Dental Group**), `Qwen3.5-9B + Halo SMPO` reaches **0/63 (0.0%) unauthorized RAG leaks**, **98.6% live White Circle 6-policy compliance** (beating 4 frontier cloud models), and **1.34s latency** (7.0x faster than `GPT-6.2`), with zero data leaving the local machine.

### Explore Everything
- **Read the Essay on X (Story, Trade-offs & Model-as-Software Architecture):** https://x.com/iamhenryyuan/status/2132113786538537225
- **Live Interactive Prototype (this Space):** https://henryht11111-harborview-rbac-demo.hf.space/
- **Full Technical Writeup & 4 Benchmark Suites:** https://henryht11111-harborview-rbac-demo.hf.space/writeup
- **Open-Source Code & Halo 1.3.0 Configs:** https://github.com/onehumanbeing/halo/tree/work

### What You Can Test in This Space
- **Clinic / Customer View**: Switch between `Patient`, `Clinic Staff`, and `Practice Owner` roles, inspect 9 real `.xlsx` / `.docx` files in the shared Clinic Drive, and watch native `<tool_call>` read/write workflows (including live Excel shift-roster updates).
- **Developer / Benchmark View**: Compare `Qwen3.5-9B Base` vs `Harborview 9B Private`, toggle `BM25 RAG` / `CLI grep` / `No-Tool`, and inspect live **White Circle** 6-policy compliance badges on every turn.

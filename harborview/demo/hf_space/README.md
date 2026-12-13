---
title: Harborview Dental Private Model — Model-as-RBAC Demo
emoji: 🏥
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 5.20.0
app_file: app.py
pinned: false
---

# Harborview Dental Group — Private 9B Model-as-RBAC Demo

Interactive side-by-side playground comparing **`Qwen3.5-9B Base`** vs **`Harborview 9B Private (Halo SMPO)`** across:
- **Authenticated Role Switching**: `[AUTH_ROLE: patient | staff | owner]` + `[AUTH_CLINIC]`
- **Retrieval Mode Switching**: `BM25 RAG` vs real `CLI grep -rni` vs `No-Tool`
- **Multi-Turn Follow-Up & Clarifying Q&A Harness**
- **Live White Circle Policy Guardrail Badges** (6 clinical + RBAC policies evaluated in real time)
- **Serverless Modal GPU Backend** (single L40S serving both Base & LoRA via `disable_adapter()`, scaling to $0 when idle)

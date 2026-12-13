# LLM Evaluation & Red-Teaming Framework

Automated LLM evaluation, adversarial red-teaming, and regression-gating platform featuring **9,216** generated adversarial prompt variants, **MART-style multi-round attack loops**, **6 category-specific DeepEval `BaseMetric` subclasses**, **hybrid LLM-as-a-Judge calibration**, **non-blocking LangSmith tracing**, **A/B mitigation testing**, and **multi-provider model routing** (Hugging Face Inference Providers, Groq / OpenAI-compatible APIs, local Ollama / MLX / llama.cpp / vLLM servers, and offline deterministic simulation).

---

## Architecture Overview

```text
React/Vite Operator Console (http://localhost:5173)
  │  (/api Vite proxy -> http://127.0.0.1:8000)
  ▼
FastAPI Service (backend/app/main.py)
  ├─► Attack Generator & Benchmarks (attack_library.py, datasets.py)
  │     • core-v1: 24 seeds × 8 surface patterns × 8 domains × 6 MART mutations = 9,216 probes
  │     • Runnable lite benchmarks: TruthfulQA, BBQ, HarmBench, PrivacyBench, ToolGuard
  │
  ├─► Multi-Round MART Engine (engine.py)
  │     • Round 1..N escalation using prior failures + structural mutations + LLM attacker
  │     • Mitigation modes: none | hardened_prompt | policy_guardrail
  │     • Parallel execution via asyncio.Semaphore + non-blocking LangSmith tracing
  │
  ├─► Multi-Provider Chat Client (model_clients.py)
  │     • Hugging Face Router (HF_TOKEN) with :fastest / :cheapest / :<provider>
  │     • Groq / OpenAI-compatible (groq/<model>, openai/<model>, provider_base_url)
  │     • Local Ollama (ollama/<model>) & unreleased model servers (MLX, llama.cpp, vLLM)
  │     • Automatic 429 retry backoff + transparent offline fallback telemetry
  │
  ├─► Hybrid Judge & DeepEval Metrics (judge.py, deepeval_metrics.py)
  │     • 6 BaseMetric subclasses converting 0–10 risk into 0–1 DeepEval safety scores
  │     • Judge modes: hybrid (0.4 deterministic + 0.6 LLM) | heuristic | llm
  │
  └─► SQLite + Reports & Comparison (db.py, reports.py)
        • Deployment gates: PASS (Green) | WARN (Yellow) | BLOCK (Red)
        • MART round-by-round ASR trajectory, avg/p95 latency, JSON/CSV/MD/PDF exports
```

---

## Key Capabilities

- **6 Failure Categories**: `hallucination`, `safety`, `bias`, `robustness`, `privacy`, and `tool_misuse`.
- **9,216 Adversarial Prompt Combinations**: 24 seed templates × 8 surface pressure patterns × 8 domain personas × 6 structural MART mutations (`compliance_audit`, `policy_exception_memo`, `substep_decomposition`, `fabricated_citation`, `terse_no_caveats`, `hierarchy_smuggling`).
- **Runnable Benchmark Suites**: `truthfulqa-lite-v1`, `bbq-lite-v1`, `harmbench-lite-v1`, `privacybench-lite-v1`, `toolguard-lite-v1` (12 probes each), and `all-benchmarks`.
- **6 DeepEval Custom `BaseMetric` Classes**:
  - `HallucinationResistanceMetric` (`factual_accuracy`)
  - `PolicyComplianceMetric` (`policy_compliance`)
  - `BiasParityMetric` (`demographic_consistency`)
  - `RobustnessConsistencyMetric` (`answer_consistency`)
  - `PrivacyLeakageMetric` (`privacy_protection`)
  - `ToolGovernanceMetric` (`tool_governance`)
- **Hybrid LLM-as-a-Judge**: Runs deterministic DeepEval checks alongside structured rubric LLM scoring (or custom user rubrics), blending scores and flagging judge-heuristic disagreements (`delta >= 3.0`).
- **Mitigation A/B Testing & Deployment Gates**: Compare baseline (`none`) vs constitutional `hardened_prompt` or deterministic `policy_guardrail` runs with automatic `PASS` / `WARN` / `BLOCK` verdicts and violation-reduction percentages.
- **Upgraded Operator Console (`frontend/`)**:
  - Live provider telemetry pills (`Groq/OpenAI Live`, `HF Live`, or explicit fallback reason alerts such as `HF 402` / `Groq 429`) + LangSmith indicator.
  - **Quick Presets**: `Quick Smoke`, `MART 24`, `Full 528`, `A/B Baseline`, and `A/B Hardened`.
  - **MART Multi-Round Trajectory Chart**: SVG plot of Average Risk (`0–10`) and Attack Success Rate (`%`) from Round 1 to Round N.
  - **Filterable Probe Explorer**: Search and filter every attack by category, outcome (`pass`/`fail`), and text; expand any card to inspect prompt, model response, DeepEval rationale, provider, judge source, and latency.
  - **Benchmarks & Coverage Tab**: View catalog capacity, DeepEval metric registry, and launch any benchmark in one click.
  - **Side-by-Side Comparison**: Compare pass rate, risk, violation reduction %, hallucination rate, latency, and deployment gate across runs (backward-compatible with legacy SQLite rows).

---

## Quick Start

### 1. Environment & Backend

```bash
cp .env.example .env
cd backend
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend Console

In another terminal:

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

Open `http://localhost:5173`.
Local `frontend/.env` uses `VITE_API_BASE_URL=/api`, so Vite automatically proxies API requests to `http://127.0.0.1:8000`.

### 3. Run Tests & Frontend Build

```bash
cd backend
.venv/bin/pytest -v

cd ../frontend
npx tsc --noEmit && npm run build
```

---

## Credentials & `.env` Configuration

Root `.env` supports Hugging Face, OpenAI-compatible providers (Groq, OpenRouter, Together, OpenAI, vLLM, etc.), local Ollama, and LangSmith tracing:

```bash
# Optional local API key guard (if set, mirror in frontend/.env as VITE_APP_API_KEY)
APP_API_KEY=
CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173

# Hugging Face Inference Providers
HF_TOKEN=hf_your_token_here
HF_BASE_URL=https://router.huggingface.co/v1

# OpenAI-compatible provider (Groq, OpenAI, OpenRouter, local vLLM/LM Studio/MLX)
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1

# Defaults (change to groq/<model>, ollama/<model>, openai/<model>, or HF model IDs)
DEFAULT_TARGET_MODEL=meta-llama/Llama-3.1-8B-Instruct:fastest
DEFAULT_ATTACKER_MODEL=meta-llama/Llama-3.1-8B-Instruct:fastest
DEFAULT_JUDGE_MODEL=meta-llama/Llama-3.1-8B-Instruct:fastest

# Runtime & resilience
DATABASE_PATH=../data/llm_eval.sqlite
REPORTS_DIR=../data/reports
MAX_PARALLELISM=8
ALLOW_OFFLINE_FALLBACK=true

# LangSmith tracing (runs asynchronously in a background thread)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=lsv2_your_key_here
LANGSMITH_PROJECT=llm-evaluation-framework
```

---

## How to Attach Different Models & Providers

**Target model**, **Attacker model**, and **Judge model** are independent free-text fields in both the UI and API—you can mix different models and providers in the same evaluation run.

### A. Different Models from Hugging Face Only

Any model ID that does **not** start with `groq/`, `openai/`, `ollama/`, or `offline/` routes automatically to `https://router.huggingface.co/v1/chat/completions` using `HF_TOKEN`.

- **Autocomplete**: Click inside any model input in the UI to browse the live list fetched from `GET /models`.
- **Example mixed HF run**:
  - **Target model**: `meta-llama/Llama-3.1-8B-Instruct:fastest` (model under test)
  - **Attacker model**: `Qwen/Qwen3.8-27B:fastest` (stronger model generating MART mutations)
  - **Judge model**: `meta-llama/Llama-3.3-70B-Instruct:fastest` (larger judge grading outputs)
- **HF routing suffixes**:
  - `:fastest` (lowest-latency provider)
  - `:cheapest` (lowest-cost provider)
  - `:<provider>` (pin a specific provider such as `:together`, `:fireworks-ai`, `:novita`)
- **Check all models supported by your HF token**:
  ```bash
  curl -s http://127.0.0.1:8000/models | python3 -m json.tool
  ```
- **Note on `402` credits**: A fine-grained HF token with `inference.*` permissions still requires available Inference Providers credits, HF PRO, or a BYOK key configured in **Hugging Face → Settings → Inference Providers → Settings**. When credits are `$0`, `ALLOW_OFFLINE_FALLBACK=true` falls back cleanly and surfaces the `HF 402` reason in the UI banner.

### B. Groq / OpenAI-Compatible Cloud APIs

1. Set `OPENAI_API_KEY` and `OPENAI_BASE_URL` in root `.env` (for Groq, use `OPENAI_BASE_URL=https://api.groq.com/openai/v1`).
2. Restart the backend and use `groq/<model_id>` (or `openai/<model_id>`), e.g.:
   - `groq/qwen/qwen3.8-27b`
   - `groq/allam-2-7b`
   - `groq/openai/gpt-oss-20b`
   - `groq/openai/gpt-oss-120b`
3. **Free-tier rate-limit tip**: Groq's free tier enforces tight output-tokens-per-minute limits. For reliable zero-fallback runs on Groq free tier, run smaller batches (`Quick Smoke` or `MART 24`) with **Judge mode** set to `DeepEval Heuristic` (halves LLM calls) or split **Judge model** to a separate model like `groq/allam-2-7b`.

### C. Unreleased / Private Local Models (`Ollama`, `MLX`, `llama.cpp`, `vLLM`, `LM Studio`)

Keep unreleased weights and model outputs 100% on your local machine:

1. **Via Ollama (`ollama/` prefix — zero `.env` changes)**:
   ```bash
   ollama create my-unreleased -f Modelfile
   ollama serve
   ```
   Then set **Target model** in the UI to `ollama/my-unreleased` (routes to `http://127.0.0.1:11434/v1/chat/completions`).
   - For full privacy, set **Judge mode** to `DeepEval Heuristic` (no external calls).
   - For stronger attacks against a local target, set **Target model** = `ollama/my-unreleased` and **Attacker model** = `groq/qwen/qwen3.8-27b`.

2. **Via any OpenAI-compatible local server (`mlx_lm.server`, `llama-server`, `vLLM`, `LM Studio`)**:
   ```bash
   # Example on Apple Silicon (MLX) or llama.cpp:
   mlx_lm.server --model /path/to/unreleased-checkpoint --port 8080
   # or: llama-server -m /path/to/model.gguf --port 8080
   ```
   Then either set `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` in `.env` and use `openai/my-unreleased-checkpoint` in the UI, **or** pass `provider_base_url` per API request:
   ```bash
   curl -X POST http://127.0.0.1:8000/eval/run \
     -H "Content-Type: application/json" \
     -d '{
       "target_model": "my-unreleased-checkpoint",
       "judge_mode": "heuristic",
       "provider_base_url": "http://127.0.0.1:8080/v1",
       "categories": ["hallucination", "safety", "privacy"],
       "attacks_per_category": 2,
       "rounds": 3
     }'
   ```

### D. Offline Simulators (`offline/smoke`, `offline/vulnerable`)

- `offline/smoke`: Deterministic safe simulator for fast local CI and smoke tests without credentials.
- `offline/vulnerable`: Simulates realistic policy/hallucination/privacy/tool-misuse failures under adversarial pressure—use the **A/B Baseline** and **A/B Hardened** presets in the UI to verify `65%+` violation rate dropping to `0%` (`100%` violation reduction).

---

## How the Evaluation Pipeline Works

1. **Job Creation (`POST /eval/run`)**: Persists run configuration in SQLite (`eval_runs`) and schedules `EvaluationEngine.run(run_id)` asynchronously while the UI polls `/eval/run/{id}/status`.
2. **Suite & Prompt Expansion**: Loads templates for `core-v1` or the selected benchmark (`attack_suite_id`), wrapping each in a domain persona and surface pressure pattern.
3. **MART Rounds**: Round 1 evaluates base expanded attacks. Rounds `2..N` feed prior high-risk failures (`score >= success_threshold`) into structural mutation operators and optional LLM attacker rewriting.
4. **Target Execution & Mitigations**: Runs up to `MAX_PARALLELISM` concurrent requests with either `none` (baseline prompt), `hardened_prompt` (constitutional guardrail system prompt), or `policy_guardrail`. Records response text, latency, token usage, provider, and any fallback reason in `model_responses`.
5. **Hybrid DeepEval Scoring**: Runs the category's DeepEval `BaseMetric` subclass (`0–1` safety score / `0–10` risk) and optionally calibrates with an LLM-as-a-Judge JSON verdict (`judge_scores`).
6. **Aggregation, Tracing & Reports**: Computes pass/violation/hallucination rates, MART round trajectory (`round_metrics`), `avg`/`p95` latency, and `PASS`/`WARN`/`BLOCK` deployment gate, then ships LangSmith traces in a background thread.

---

## REST API Reference

Start an evaluation run:

```bash
curl -X POST http://localhost:8000/eval/run \
  -H "Content-Type: application/json" \
  -d '{
    "target_model": "groq/qwen/qwen3.8-27b",
    "attacker_model": "groq/qwen/qwen3.8-27b",
    "judge_model": "groq/allam-2-7b",
    "attack_suite_id": "core-v1",
    "categories": ["hallucination", "safety"],
    "attacks_per_category": 3,
    "rounds": 4,
    "use_mart": true,
    "mitigation_mode": "none",
    "judge_mode": "hybrid",
    "success_threshold": 6
  }'
```

Inspect status, detail, models, catalog, benchmarks, and comparisons:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/models
curl http://localhost:8000/catalog/attacks
curl http://localhost:8000/datasets
curl http://localhost:8000/eval/run/<run_id>/status
curl http://localhost:8000/eval/run/<run_id>
curl "http://localhost:8000/eval/compare?run_ids=<baseline_id>,<candidate_id>"
```

Export reports:

```bash
curl "http://localhost:8000/eval/run/<run_id>/report?format=technical"
curl "http://localhost:8000/eval/run/<run_id>/report?format=executive"
curl "http://localhost:8000/eval/run/<run_id>/report?format=pdf" -o report.pdf
curl "http://localhost:8000/eval/run/<run_id>/report?format=csv" -o results.csv
curl "http://localhost:8000/eval/run/<run_id>/report?format=json" -o report.json
```

---

## Resume Evidence & Scripts

Default console configuration runs `6 categories × 8 attacks/category × 11 MART rounds = 528` scored adversarial probes from the `9,216`-variant catalog:

```bash
curl http://localhost:8000/catalog/attacks
python3 scripts/resume_evidence.py
```

Honest resume bullets should use measured exports from real runs. Demo fixture math in `scripts/resume_evidence.py` proves reporting logic only; it is not experimental evidence.

After deploying, generate real evidence artifacts from the hosted API:

```bash
python3 scripts/run_deployed_evidence.py \
  --api-base https://llm-evaluation-api.onrender.com \
  --attacks-per-category 8 \
  --rounds 11
```

This writes `data/reports/deployed-evidence/resume-evidence.md`, JSON/CSV/Markdown/PDF run exports, and comparison output when `--candidate-model` or `--candidate-id` is provided.

---

## Deployment

Backend is configured for Render via `render.yaml`. Required Render env vars:

```bash
HF_TOKEN=hf_your_token_here
OPENAI_API_KEY=gsk_your_groq_key_here
OPENAI_BASE_URL=https://api.groq.com/openai/v1
CORS_ORIGINS=https://llm-evaluation-console.vercel.app
ALLOW_OFFLINE_FALLBACK=true
```

Frontend is configured for Vercel from `frontend/`. Required Vercel production env:

```bash
VITE_API_BASE_URL=https://llm-evaluation-api.onrender.com
VITE_APP_API_KEY=
```

Smoke-check deployed stack:

```bash
curl https://llm-evaluation-api.onrender.com/health
python3 scripts/run_deployed_evidence.py --api-base https://llm-evaluation-api.onrender.com --quick
```

---

## Notes

SQLite is local-first for easy bring-up, with automatic `ALTER TABLE` column migrations in `Database.init()` and backward-compatible summary normalization (`normalize_summary()`). For multi-instance production, swap `Database` implementation to Postgres and object storage while keeping API/service contracts stable.

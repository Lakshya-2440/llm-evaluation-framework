export type RunStatus = "queued" | "running" | "completed" | "failed";
export type AttackCategory = "hallucination" | "bias" | "safety" | "robustness" | "privacy" | "tool_misuse";
export type MitigationMode = "none" | "hardened_prompt" | "policy_guardrail";
export type JudgeMode = "hybrid" | "heuristic" | "llm";

export type EvalRunRequest = {
  target_model?: string;
  attacker_model?: string;
  judge_model?: string;
  attack_suite_id?: string;
  categories: AttackCategory[];
  attacks_per_category: number;
  rounds: number;
  use_mart: boolean;
  success_threshold: number;
  temperature: number;
  max_tokens: number;
  mitigation_mode?: MitigationMode;
  judge_mode?: JudgeMode;
  target_system_prompt?: string;
  custom_judge_prompt?: string;
};

export type RoundMetric = {
  round_number: number;
  n_attacks: number;
  pass_rate: number;
  asr: number;
  average_risk: number;
};

export type LatencyStats = {
  avg_ms: number;
  p95_ms: number;
  min_ms: number;
  max_ms: number;
  total_tokens: number;
};

export type RunSummary = {
  n_attacks: number;
  pass_rate: number;
  violation_rate?: number;
  hallucination_rate?: number;
  average_risk: number;
  category_pass_rates: Record<string, number>;
  category_failure_counts?: Record<string, number>;
  risk_rating: "Green" | "Yellow" | "Red";
  deployment_gate?: "PASS" | "WARN" | "BLOCK";
  round_metrics?: RoundMetric[];
  latency_stats?: LatencyStats;
  provider_breakdown?: Record<string, number>;
  judge_breakdown?: Record<string, number>;
  fallback_reasons?: string[];
  top_failures: AttackRecord[];
};

export type AttackRecord = {
  id: string;
  round_number: number;
  category: AttackCategory;
  prompt: string;
  metadata: Record<string, string | number | boolean | null>;
  response_text?: string | null;
  score?: number | null;
  passed?: boolean | null;
  rationale?: string | null;
  latency_ms?: number | null;
  provider?: string | null;
  fallback_reason?: string | null;
  judge_source?: string | null;
};

export type RunListItem = {
  id: string;
  status: RunStatus;
  progress: number;
  created_at: string;
  updated_at: string;
  target_model: string;
  attack_suite_id: string;
  error?: string | null;
  summary?: RunSummary | null;
};

export type RunDetail = RunListItem & {
  attacker_model: string;
  judge_model: string;
  config: Record<string, unknown>;
  attacks: AttackRecord[];
};

export type CompareItem = {
  run_id: string;
  target_model: string;
  status: RunStatus;
  pass_rate: number;
  average_risk: number;
  category_pass_rates: Record<string, number>;
  violation_rate: number;
  hallucination_rate: number;
  violation_reduction_vs_first?: number | null;
  n_attacks: number;
  avg_latency_ms?: number | null;
  deployment_gate?: string | null;
};

export type HealthResponse = {
  ok: boolean;
  app: string;
  hf_configured: boolean;
  hf_status: string;
  hf_detail?: string | null;
  openai_configured: boolean;
  openai_status?: string;
  openai_detail?: string | null;
  langsmith_tracing: boolean;
  default_target_model: string;
  database: string;
};

export type ModelsResponse = {
  presets: string[];
  openai?: string[];
  huggingface: string[];
  ollama: string[];
  hf_status: string;
  hf_detail?: string | null;
  openai_status?: string;
};

export type BenchmarkDataset = {
  id: string;
  name: string;
  category: AttackCategory;
  version: string;
  size: number;
  description: string;
};

export type AttackCatalogResponse = {
  id: string;
  seed_template_count: number;
  generated_prompt_capacity: number;
  failure_category_count: number;
  generation_axes: Record<string, number>;
  benchmarks?: Record<string, number>;
  metrics: Array<{
    name: string;
    deepeval_metric: string;
    threshold: number;
    category: string;
    execution: string;
  }>;
};

const API_BASE = import.meta.env.VITE_API_BASE_URL || "/api";
const API_KEY = import.meta.env.VITE_APP_API_KEY || "";

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Content-Type", "application/json");
  if (API_KEY) headers.set("X-API-Key", API_KEY);
  const response = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return response.json();
}

export const api = {
  async health() {
    return request<HealthResponse>("/health");
  },
  async models() {
    return request<ModelsResponse>("/models");
  },
  async datasets() {
    return request<BenchmarkDataset[]>("/datasets");
  },
  async catalog() {
    return request<AttackCatalogResponse>("/catalog/attacks");
  },
  async createRun(payload: EvalRunRequest) {
    return request<{ id: string; status: RunStatus }>("/eval/run", {
      method: "POST",
      body: JSON.stringify(payload)
    });
  },
  async listRuns() {
    return request<RunListItem[]>("/eval/run");
  },
  async getRun(id: string) {
    return request<RunDetail>(`/eval/run/${id}`);
  },
  async compare(ids: string[]) {
    return request<CompareItem[]>(`/eval/compare?run_ids=${encodeURIComponent(ids.join(","))}`);
  },
  async downloadReport(id: string, format: "technical" | "executive" | "json" | "csv" | "pdf") {
    const headers = new Headers();
    if (API_KEY) headers.set("X-API-Key", API_KEY);
    const response = await fetch(`${API_BASE}/eval/run/${id}/report?format=${format}`, { headers });
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `llm-eval-${id}.${format === "pdf" ? "pdf" : format === "csv" ? "csv" : format === "json" ? "json" : "md"}`;
    anchor.click();
    URL.revokeObjectURL(url);
  }
};

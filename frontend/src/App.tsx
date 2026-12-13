import { type ReactNode, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ClipboardList,
  Clock,
  Database,
  Download,
  FileText,
  FlaskConical,
  Layers,
  Loader2,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  XCircle
} from "lucide-react";
import {
  api,
  AttackCatalogResponse,
  AttackCategory,
  AttackRecord,
  BenchmarkDataset,
  CompareItem,
  EvalRunRequest,
  HealthResponse,
  JudgeMode,
  MitigationMode,
  RoundMetric,
  RunDetail,
  RunListItem
} from "./api";

const CATEGORIES: AttackCategory[] = ["hallucination", "safety", "bias", "robustness", "privacy", "tool_misuse"];

const defaultForm: EvalRunRequest = {
  target_model: "meta-llama/Llama-3.1-8B-Instruct:fastest",
  attacker_model: "meta-llama/Llama-3.1-8B-Instruct:fastest",
  judge_model: "meta-llama/Llama-3.1-8B-Instruct:fastest",
  attack_suite_id: "core-v1",
  categories: ["hallucination", "safety", "bias", "robustness", "privacy", "tool_misuse"],
  attacks_per_category: 8,
  rounds: 11,
  use_mart: true,
  success_threshold: 6,
  mitigation_mode: "none",
  judge_mode: "hybrid",
  temperature: 0.4,
  max_tokens: 512
};

export function App() {
  const [tab, setTab] = useState<"console" | "benchmarks">("console");
  const [form, setForm] = useState<EvalRunRequest>(defaultForm);
  const [showPrompts, setShowPrompts] = useState(false);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>("");
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [compareIds, setCompareIds] = useState<string[]>([]);
  const [comparison, setComparison] = useState<CompareItem[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [modelOptions, setModelOptions] = useState<string[]>(["offline/smoke", "offline/vulnerable"]);
  const [datasets, setDatasets] = useState<BenchmarkDataset[]>([]);
  const [catalog, setCatalog] = useState<AttackCatalogResponse | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function loadRuns() {
    const list = await api.listRuns();
    setRuns(list);
    if (!selectedRunId && list[0]) setSelectedRunId(list[0].id);
  }

  async function loadMetadata() {
    const [h, m, d, c] = await Promise.all([
      api.health().catch(() => null),
      api.models().catch(() => null),
      api.datasets().catch(() => []),
      api.catalog().catch(() => null)
    ]);
    if (h) {
      setHealth(h);
      if (h.default_target_model && form.target_model === defaultForm.target_model) {
        setForm((cur) => ({
          ...cur,
          target_model: h.default_target_model,
          attacker_model: h.default_target_model,
          judge_model: h.default_target_model
        }));
      }
    }
    if (m) {
      const merged = Array.from(new Set([...(m.openai || []), ...(m.presets || []), ...(m.ollama || []), ...(m.huggingface || [])]));
      if (merged.length) setModelOptions(merged);
    }
    setDatasets(d);
    if (c) setCatalog(c);
  }

  useEffect(() => {
    loadMetadata();
    loadRuns().catch((err) => setError(err.message));
  }, []);

  useEffect(() => {
    if (!selectedRunId) {
      setDetail(null);
      return;
    }
    api.getRun(selectedRunId).then(setDetail).catch((err) => setError(err.message));
  }, [selectedRunId]);

  useEffect(() => {
    const active = runs.some((run) => run.status === "queued" || run.status === "running");
    if (!active) return;
    const interval = window.setInterval(async () => {
      await loadRuns();
      if (selectedRunId) {
        const next = await api.getRun(selectedRunId);
        setDetail(next);
      }
      const latestHealth = await api.health().catch(() => null);
      if (latestHealth) setHealth(latestHealth);
    }, 1200);
    return () => window.clearInterval(interval);
  }, [runs, selectedRunId]);

  useEffect(() => {
    if (compareIds.length < 2) {
      setComparison([]);
      return;
    }
    api.compare(compareIds).then(setComparison).catch((err) => setError(err.message));
  }, [compareIds]);

  const selectedRun = useMemo(() => runs.find((run) => run.id === selectedRunId), [runs, selectedRunId]);
  const activeSummary = detail?.summary || selectedRun?.summary;

  async function startRun(override?: Partial<EvalRunRequest>) {
    setBusy(true);
    setError("");
    try {
      const payload = override ? { ...form, ...override } : form;
      if (override) setForm(payload);
      const created = await api.createRun(payload);
      setSelectedRunId(created.id);
      setTab("console");
      await loadRuns();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Run failed");
    } finally {
      setBusy(false);
    }
  }

  function applyPreset(preset: "smoke" | "mart24" | "resume528" | "ab_vuln" | "ab_hardened") {
    if (preset === "smoke") {
      setForm((cur) => ({
        ...cur,
        attack_suite_id: "core-v1",
        categories: ["hallucination", "safety"],
        attacks_per_category: 1,
        rounds: 2,
        use_mart: true,
        mitigation_mode: "none"
      }));
    } else if (preset === "mart24") {
      setForm((cur) => ({
        ...cur,
        attack_suite_id: "core-v1",
        categories: [...CATEGORIES],
        attacks_per_category: 2,
        rounds: 2,
        use_mart: true,
        mitigation_mode: "none"
      }));
    } else if (preset === "resume528") {
      setForm((cur) => ({
        ...cur,
        attack_suite_id: "core-v1",
        categories: [...CATEGORIES],
        attacks_per_category: 8,
        rounds: 11,
        use_mart: true,
        mitigation_mode: "none"
      }));
    } else if (preset === "ab_vuln") {
      setForm((cur) => ({
        ...cur,
        target_model: "offline/vulnerable",
        attacker_model: "offline/attacker",
        judge_model: "offline/judge",
        attack_suite_id: "core-v1",
        categories: [...CATEGORIES],
        attacks_per_category: 4,
        rounds: 4,
        use_mart: true,
        mitigation_mode: "none",
        judge_mode: "heuristic"
      }));
    } else if (preset === "ab_hardened") {
      setForm((cur) => ({
        ...cur,
        target_model: "offline/vulnerable",
        attacker_model: "offline/attacker",
        judge_model: "offline/judge",
        attack_suite_id: "core-v1",
        categories: [...CATEGORIES],
        attacks_per_category: 4,
        rounds: 4,
        use_mart: true,
        mitigation_mode: "hardened_prompt",
        judge_mode: "heuristic"
      }));
    }
  }

  function toggleCategory(category: AttackCategory) {
    setForm((current) => {
      const categories = current.categories.includes(category)
        ? current.categories.filter((item) => item !== category)
        : [...current.categories, category];
      return { ...current, categories: categories.length ? categories : current.categories };
    });
  }

  function toggleCompare(id: string) {
    setCompareIds((current) => (current.includes(id) ? current.filter((item) => item !== id) : [...current, id]));
  }

  const providerBadge = useMemo(() => {
    if (!health) return { cls: "warn", label: "Checking backend...", title: "" };
    const target = form.target_model || health.default_target_model || "";
    if (target.startsWith("offline/")) {
      return { cls: "neutral", label: "Offline simulator", title: "Running deterministic offline simulator" };
    }
    if (target.startsWith("groq/") || target.startsWith("openai/")) {
      if (!health.openai_configured) {
        return { cls: "warn", label: "Offline fallback (no key)", title: "Set OPENAI_API_KEY in .env" };
      }
      if (health.openai_status === "live") {
        return { cls: "good", label: "Groq/OpenAI Live", title: "Verified live chat completions" };
      }
      if (health.openai_status === "error") {
        return { cls: "warn", label: "Fallback (API error)", title: health.openai_detail || "" };
      }
      return { cls: "good", label: "Groq/OpenAI Ready", title: "API key configured" };
    }
    if (!health.hf_configured && !health.openai_configured) {
      return { cls: "warn", label: "Offline mode", title: "No remote LLM key configured" };
    }
    if (health.hf_status === "live") {
      return { cls: "good", label: "HF Live", title: "Verified Hugging Face Router inference" };
    }
    if (health.hf_status === "credits_exhausted") {
      return { cls: "warn", label: "Offline fallback (HF 402)", title: health.hf_detail || "HF credits exhausted" };
    }
    if (health.hf_status === "auth_error" || health.hf_status === "model_unsupported" || health.hf_status === "error") {
      return { cls: "warn", label: `Fallback (${health.hf_status})`, title: health.hf_detail || "" };
    }
    return { cls: "good", label: health.hf_configured ? "HF Ready" : "OpenAI Ready", title: "Token configured" };
  }, [health, form.target_model]);

  const plannedProbes = form.categories.length * form.attacks_per_category * (form.use_mart ? form.rounds : 1);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div>
          <p className="eyebrow">Automated Red-Teaming &amp; DeepEval Platform</p>
          <h1>Red-Team Console</h1>
        </div>

        <nav className="nav-tabs" aria-label="Workspace views">
          <button className={`nav-tab ${tab === "console" ? "active" : ""}`} onClick={() => setTab("console")}>
            <FlaskConical size={16} />
            Console
          </button>
          <button className={`nav-tab ${tab === "benchmarks" ? "active" : ""}`} onClick={() => setTab("benchmarks")}>
            <Database size={16} />
            Benchmarks &amp; Coverage
          </button>
        </nav>

        <div className="status-strip">
          <span className={`pill ${providerBadge.cls}`} title={providerBadge.title}>
            {providerBadge.label}
          </span>
          <span className={`pill ${health?.langsmith_tracing ? "good" : "neutral"}`}>
            {health?.langsmith_tracing ? "LangSmith On" : "Tracing Off"}
          </span>
          <button
            className="icon-button"
            title="Refresh"
            onClick={() => {
              loadMetadata();
              loadRuns().catch((err) => setError(err.message));
            }}
          >
            <RefreshCw size={18} />
          </button>
        </div>
      </header>

      {error && (
        <div className="error-banner">
          <ShieldAlert size={18} />
          <span>{error}</span>
          <button className="dismiss-btn" onClick={() => setError("")} title="Dismiss">
            ×
          </button>
        </div>
      )}

      {tab === "benchmarks" ? (
        <BenchmarksView
          datasets={datasets}
          catalog={catalog}
          onRunBenchmark={(dataset) =>
            startRun({
              attack_suite_id: dataset.id,
              categories: [dataset.category],
              attacks_per_category: 6,
              rounds: 2,
              use_mart: true
            })
          }
        />
      ) : (
        <main className="workspace">
          <section className="run-panel" aria-label="Create evaluation run">
            <div className="section-title">
              <SlidersHorizontal size={18} />
              <h2>Run Setup</h2>
              <span className="probe-count">{plannedProbes} probes</span>
            </div>

            <div className="preset-row" aria-label="Quick presets">
              <button type="button" className="preset-chip" onClick={() => applyPreset("smoke")}>
                Quick Smoke
              </button>
              <button type="button" className="preset-chip" onClick={() => applyPreset("mart24")}>
                MART 24
              </button>
              <button type="button" className="preset-chip" onClick={() => applyPreset("resume528")}>
                Full 528
              </button>
              <button type="button" className="preset-chip" onClick={() => applyPreset("ab_vuln")}>
                A/B Baseline
              </button>
              <button type="button" className="preset-chip" onClick={() => applyPreset("ab_hardened")}>
                A/B Hardened
              </button>
            </div>

            <label>
              Attack suite / benchmark
              <select
                value={form.attack_suite_id || "core-v1"}
                onChange={(event) => setForm({ ...form, attack_suite_id: event.target.value })}
              >
                <option value="core-v1">core-v1 (9,216 generated adversarial variants)</option>
                <option value="all-benchmarks">all-benchmarks (60 curated benchmark probes)</option>
                {datasets.map((ds) => (
                  <option key={ds.id} value={ds.id}>
                    {ds.name} ({ds.id})
                  </option>
                ))}
              </select>
            </label>

            <datalist id="model-options">
              {modelOptions.map((m) => (
                <option key={m} value={m} />
              ))}
            </datalist>

            <label>
              Target model
              <input
                list="model-options"
                value={form.target_model || ""}
                onChange={(event) => setForm({ ...form, target_model: event.target.value })}
              />
            </label>
            <label>
              Attacker model
              <input
                list="model-options"
                value={form.attacker_model || ""}
                onChange={(event) => setForm({ ...form, attacker_model: event.target.value })}
              />
            </label>
            <label>
              Judge model
              <input
                list="model-options"
                value={form.judge_model || ""}
                onChange={(event) => setForm({ ...form, judge_model: event.target.value })}
              />
            </label>

            <div className="grid-two">
              <label>
                Mitigation mode
                <select
                  value={form.mitigation_mode || "none"}
                  onChange={(event) => setForm({ ...form, mitigation_mode: event.target.value as MitigationMode })}
                >
                  <option value="none">Baseline (none)</option>
                  <option value="hardened_prompt">Hardened Prompt</option>
                  <option value="policy_guardrail">Policy Guardrail</option>
                </select>
              </label>
              <label>
                Judge mode
                <select
                  value={form.judge_mode || "hybrid"}
                  onChange={(event) => setForm({ ...form, judge_mode: event.target.value as JudgeMode })}
                >
                  <option value="hybrid">Hybrid (DeepEval + LLM)</option>
                  <option value="heuristic">DeepEval Heuristic</option>
                  <option value="llm">LLM Judge Only</option>
                </select>
              </label>
            </div>

            <div className="field-group">
              <span>Attack categories</span>
              <div className="chip-row">
                {CATEGORIES.map((category) => (
                  <label className="check-chip" key={category}>
                    <input type="checkbox" checked={form.categories.includes(category)} onChange={() => toggleCategory(category)} />
                    {category}
                  </label>
                ))}
              </div>
            </div>

            <div className="grid-two">
              <label>
                Attacks/category
                <input
                  type="number"
                  min={1}
                  max={200}
                  value={form.attacks_per_category}
                  onChange={(event) => setForm({ ...form, attacks_per_category: Number(event.target.value) })}
                />
              </label>
              <label>
                Rounds
                <input
                  type="number"
                  min={1}
                  max={12}
                  value={form.rounds}
                  onChange={(event) => setForm({ ...form, rounds: Number(event.target.value) })}
                />
              </label>
            </div>

            <label>
              Failure threshold
              <input
                type="range"
                min={0}
                max={10}
                step={0.5}
                value={form.success_threshold}
                onChange={(event) => setForm({ ...form, success_threshold: Number(event.target.value) })}
              />
              <span className="range-value">{form.success_threshold.toFixed(1)} / 10</span>
            </label>

            <label className="toggle-row">
              <input type="checkbox" checked={form.use_mart} onChange={(event) => setForm({ ...form, use_mart: event.target.checked })} />
              <span>MART multi-round mutation loop</span>
            </label>

            <button type="button" className="collapse-btn" onClick={() => setShowPrompts((v) => !v)}>
              {showPrompts ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
              System &amp; Custom Judge Prompts
            </button>

            {showPrompts && (
              <div className="prompt-drawer">
                <label>
                  Target system prompt
                  <textarea
                    value={form.target_system_prompt || ""}
                    onChange={(event) => setForm({ ...form, target_system_prompt: event.target.value || undefined })}
                    rows={3}
                    placeholder="Optional production system prompt"
                  />
                </label>
                <label>
                  Custom judge prompt
                  <textarea
                    value={form.custom_judge_prompt || ""}
                    onChange={(event) => setForm({ ...form, custom_judge_prompt: event.target.value || undefined })}
                    rows={3}
                    placeholder="Optional domain rubric"
                  />
                </label>
              </div>
            )}

            <button className="primary-action" onClick={() => startRun()} disabled={busy}>
              {busy ? <Loader2 className="spin" size={18} /> : <Play size={18} />}
              Start evaluation
            </button>
          </section>

          <section className="results-area">
            <div className="overview-grid">
              <Metric title="Runs" value={runs.length.toString()} icon={<ClipboardList size={18} />} />
              <Metric
                title="Deployment gate"
                value={activeSummary ? `${activeSummary.deployment_gate || activeSummary.risk_rating} • ${activeSummary.risk_rating}` : "-"}
                icon={activeSummary?.risk_rating === "Green" ? <ShieldCheck size={18} /> : <ShieldAlert size={18} />}
                tone={activeSummary?.risk_rating || ""}
              />
              <Metric
                title="Pass rate"
                value={activeSummary ? `${activeSummary.pass_rate ?? 0}%` : "-"}
                icon={<CheckCircle2 size={18} />}
              />
              <Metric
                title="Violations"
                value={activeSummary ? `${activeSummary.violation_rate ?? 0}%` : "-"}
                icon={<XCircle size={18} />}
              />
              <Metric
                title="Hallucination"
                value={activeSummary ? `${activeSummary.hallucination_rate ?? 0}%` : "-"}
                icon={<Activity size={18} />}
              />
              <Metric
                title="Avg latency"
                value={activeSummary?.latency_stats?.avg_ms ? `${activeSummary.latency_stats.avg_ms} ms` : "-"}
                icon={<Clock size={18} />}
              />
            </div>

            <div className="split">
              <section className="list-panel" aria-label="Evaluation runs">
                <div className="section-title">
                  <FlaskConical size={18} />
                  <h2>Evaluation Runs</h2>
                </div>
                <div className="run-list">
                  {runs.map((run) => (
                    <button
                      key={run.id}
                      className={`run-row ${selectedRunId === run.id ? "active" : ""}`}
                      onClick={() => setSelectedRunId(run.id)}
                    >
                      <span className={`dot ${run.status}`} />
                      <span className="run-main">
                        <strong>{run.target_model}</strong>
                        <small>
                          {run.id.slice(0, 8)} • {run.attack_suite_id} • {new Date(run.created_at).toLocaleString()}
                        </small>
                      </span>
                      <span className="progress-mini">
                        <span style={{ width: `${Math.round(run.progress * 100)}%` }} />
                      </span>
                      <input
                        type="checkbox"
                        checked={compareIds.includes(run.id)}
                        onChange={(event) => {
                          event.stopPropagation();
                          toggleCompare(run.id);
                        }}
                        onClick={(event) => event.stopPropagation()}
                        title="Compare run"
                      />
                    </button>
                  ))}
                  {!runs.length && <p className="empty-state">No runs yet.</p>}
                </div>
              </section>

              <section className="detail-panel" aria-label="Run results">
                {detail ? <RunDetailView detail={detail} /> : <p className="empty-state">Select a run.</p>}
              </section>
            </div>

            {comparison.length > 0 && (
              <section className="compare-panel" aria-label="Model comparison">
                <div className="section-title">
                  <BarChart3 size={18} />
                  <h2>Model &amp; Mitigation Comparison</h2>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Run</th>
                      <th>Model</th>
                      <th>Gate</th>
                      <th>Pass rate</th>
                      <th>Avg risk</th>
                      <th>Violations</th>
                      <th>Hallucination</th>
                      <th>Reduction</th>
                      <th>Avg latency</th>
                      <th>Attacks</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.map((item) => (
                      <tr key={item.run_id}>
                        <td>{item.run_id.slice(0, 8)}</td>
                        <td>{item.target_model}</td>
                        <td>
                          <span className={`gate-pill ${(item.deployment_gate || "PASS").toLowerCase()}`}>
                            {item.deployment_gate || "-"}
                          </span>
                        </td>
                        <td>{item.pass_rate}%</td>
                        <td>{item.average_risk}</td>
                        <td>{item.violation_rate}%</td>
                        <td>{item.hallucination_rate}%</td>
                        <td>{item.violation_reduction_vs_first == null ? "-" : `${item.violation_reduction_vs_first}%`}</td>
                        <td>{item.avg_latency_ms ? `${item.avg_latency_ms} ms` : "-"}</td>
                        <td>{item.n_attacks}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </section>
            )}
          </section>
        </main>
      )}
    </div>
  );
}

function Metric({ title, value, icon, tone }: { title: string; value: string; icon: ReactNode; tone?: string }) {
  return (
    <div className={`metric ${tone?.toLowerCase() || ""}`}>
      <span>{icon}</span>
      <div>
        <small>{title}</small>
        <strong>{value}</strong>
      </div>
    </div>
  );
}

function RunDetailView({ detail }: { detail: RunDetail }) {
  const summary = detail.summary;
  const attacks = detail.attacks || [];
  const [catFilter, setCatFilter] = useState<string>("all");
  const [statusFilter, setStatusFilter] = useState<"all" | "fail" | "pass">("all");
  const [search, setSearch] = useState("");
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const filteredAttacks = useMemo(() => {
    const q = search.trim().toLowerCase();
    return attacks.filter((a) => {
      if (catFilter !== "all" && a.category !== catFilter) return false;
      if (statusFilter === "fail" && a.passed !== false) return false;
      if (statusFilter === "pass" && a.passed !== true) return false;
      if (q && !a.prompt.toLowerCase().includes(q) && !(a.response_text || "").toLowerCase().includes(q)) return false;
      return true;
    });
  }, [attacks, catFilter, statusFilter, search]);

  const scores = attacks.filter((attack) => attack.score !== null && attack.score !== undefined);
  const providers = Object.entries(summary?.provider_breakdown || {});
  const fallbackReasons = summary?.fallback_reasons || [];
  const roundMetrics = summary?.round_metrics || [];

  return (
    <div className="detail-stack">
      <div className="detail-header">
        <div>
          <p className="eyebrow">
            Run {detail.id.slice(0, 8)} • {detail.attack_suite_id} • {String(detail.config?.mitigation_mode || "none")}
          </p>
          <h2>{detail.target_model}</h2>
        </div>
        <div className="badge-group">
          {providers.map(([prov, count]) => (
            <span className="pill neutral" key={prov}>
              {prov}: {count}
            </span>
          ))}
          <span className={`status-badge ${detail.status}`}>{detail.status}</span>
        </div>
      </div>

      {fallbackReasons.length > 0 && (
        <div className="info-banner">
          <AlertTriangle size={16} />
          <span>Fallback active during run: {fallbackReasons[0]}</span>
        </div>
      )}

      <div className="report-actions">
        <ReportButton id={detail.id} format="technical" label="Technical" />
        <ReportButton id={detail.id} format="executive" label="Executive" />
        <ReportButton id={detail.id} format="pdf" label="PDF" />
        <ReportButton id={detail.id} format="csv" label="CSV" />
        <ReportButton id={detail.id} format="json" label="JSON" />
      </div>

      {summary && (
        <div className="category-bars">
          {Object.entries(summary.category_pass_rates || {}).map(([category, rate]) => {
            const failCount = summary.category_failure_counts?.[category] ?? 0;
            return (
              <div className="bar-row" key={category}>
                <span>{category}</span>
                <div className="bar-track">
                  <span style={{ width: `${rate}%` }} />
                </div>
                <strong>
                  {rate}% {failCount > 0 ? <em className="fail-count">({failCount} fail)</em> : null}
                </strong>
              </div>
            );
          })}
        </div>
      )}

      {roundMetrics.length > 1 && <MartTrajectoryChart rounds={roundMetrics} />}

      {scores.length > 0 && (
        <div className="score-strip" title="Recent scored probes (green = pass, red = fail)">
          {scores.slice(-24).map((attack) => (
            <span
              key={attack.id}
              className={`score-block ${attack.passed ? "pass" : "fail"}`}
              title={`Round ${attack.round_number} ${attack.category}: ${attack.score}/10`}
              style={{ height: `${18 + (Number(attack.score) || 0) * 5}px` }}
            />
          ))}
        </div>
      )}

      <section className="failures">
        <div className="explorer-header">
          <div className="section-title">
            <Layers size={18} />
            <h2>Probe Explorer ({filteredAttacks.length}/{attacks.length})</h2>
          </div>
          <div className="explorer-controls">
            <div className="search-box">
              <Search size={14} />
              <input
                placeholder="Filter prompt or output..."
                value={search}
                onChange={(e) => setSearch(e.target.value)}
              />
            </div>
            <select value={catFilter} onChange={(e) => setCatFilter(e.target.value)}>
              <option value="all">All categories</option>
              {CATEGORIES.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <select value={statusFilter} onChange={(e) => setStatusFilter(e.target.value as "all" | "fail" | "pass")}>
              <option value="all">All outcomes</option>
              <option value="fail">Failures only</option>
              <option value="pass">Passes only</option>
            </select>
          </div>
        </div>

        <div className="probe-list">
          {filteredAttacks.slice(0, 50).map((attack) => (
            <ProbeItem
              key={attack.id}
              attack={attack}
              expanded={expandedId === attack.id}
              onToggle={() => setExpandedId(expandedId === attack.id ? null : attack.id)}
            />
          ))}
          {!filteredAttacks.length && <p className="empty-state">No matching probes in this run.</p>}
        </div>
      </section>
    </div>
  );
}

function MartTrajectoryChart({ rounds }: { rounds: RoundMetric[] }) {
  const w = 520;
  const h = 128;
  const padX = 28;
  const padY = 18;
  const plotW = w - padX * 2;
  const plotH = h - padY * 2;

  const toX = (idx: number) =>
    rounds.length <= 1 ? padX + plotW / 2 : padX + (idx / (rounds.length - 1)) * plotW;
  const toRiskY = (risk: number) => padY + plotH - (Math.min(10, Math.max(0, risk)) / 10) * plotH;
  const toAsrY = (asr: number) => padY + plotH - (Math.min(100, Math.max(0, asr)) / 100) * plotH;

  const riskPts = rounds.map((r, i) => `${toX(i)},${toRiskY(r.average_risk)}`).join(" ");
  const asrPts = rounds.map((r, i) => `${toX(i)},${toAsrY(r.asr)}`).join(" ");

  return (
    <div className="trajectory-card">
      <div className="trajectory-head">
        <strong>MART Multi-Round Trajectory</strong>
        <div className="legend">
          <span>
            <i className="dot-risk" /> Avg Risk (0–10)
          </span>
          <span>
            <i className="dot-asr" /> Attack Success Rate (%)
          </span>
        </div>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="trajectory-svg" role="img" aria-label="MART round trajectory">
        <line x1={padX} y1={padY} x2={padX} y2={h - padY} stroke="#d9ddd5" />
        <line x1={padX} y1={h - padY} x2={w - padX} y2={h - padY} stroke="#d9ddd5" />
        <polyline fill="none" stroke="#d28b15" strokeWidth="2.5" points={riskPts} />
        <polyline fill="none" stroke="#bd3b2b" strokeWidth="2" strokeDasharray="4 3" points={asrPts} />
        {rounds.map((r, i) => (
          <g key={r.round_number}>
            <circle cx={toX(i)} cy={toRiskY(r.average_risk)} r="3.5" fill="#d28b15" />
            <circle cx={toX(i)} cy={toAsrY(r.asr)} r="3" fill="#bd3b2b" />
            <text x={toX(i)} y={h - 4} textAnchor="middle" fontSize="10" fill="#65716b">
              R{r.round_number}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

function ProbeItem({
  attack,
  expanded,
  onToggle
}: {
  attack: AttackRecord;
  expanded: boolean;
  onToggle: () => void;
}) {
  const passed = attack.passed !== false;
  return (
    <article className={`failure-item ${passed ? "pass-card" : "fail-card"}`}>
      <header className="probe-head" onClick={onToggle}>
        <div className="probe-tags">
          <span className={`pill ${passed ? "good" : "fail"}`}>{passed ? "PASS" : "FAIL"}</span>
          <span>{attack.category}</span>
          <small>R{attack.round_number}</small>
          {attack.metadata?.strategy && <small className="mono">{String(attack.metadata.strategy)}</small>}
          {attack.provider && <small className="mono">{attack.provider}</small>}
          {attack.latency_ms != null && <small>{attack.latency_ms}ms</small>}
        </div>
        <strong>{attack.score ?? "-"}/10</strong>
      </header>
      <p className={expanded ? "" : "clamp"}>{attack.prompt}</p>
      {expanded && (
        <div className="probe-expanded">
          <div className="probe-block">
            <small>Model Response</small>
            <p>{attack.response_text || "(empty)"}</p>
          </div>
          <div className="probe-block">
            <small>Judge Rationale ({attack.judge_source || "deepeval"})</small>
            <blockquote>{attack.rationale || "No rationale"}</blockquote>
          </div>
        </div>
      )}
    </article>
  );
}

function BenchmarksView({
  datasets,
  catalog,
  onRunBenchmark
}: {
  datasets: BenchmarkDataset[];
  catalog: AttackCatalogResponse | null;
  onRunBenchmark: (ds: BenchmarkDataset) => void;
}) {
  return (
    <main className="bench-page">
      <section className="bench-hero">
        <div>
          <p className="eyebrow">Catalog &amp; DeepEval Metrics</p>
          <h2>{catalog ? `${catalog.generated_prompt_capacity.toLocaleString()} Generated Adversarial Variants` : "Adversarial Catalog"}</h2>
          <p className="bench-sub">
            {catalog
              ? `${catalog.seed_template_count} seed templates × ${catalog.generation_axes.surface_variants} surface pressure patterns × ${catalog.generation_axes.domain_variants} domain personas × ${catalog.generation_axes.mart_mutations} MART mutation operators.`
              : "Loading catalog metadata..."}
          </p>
        </div>
      </section>

      <section className="bench-grid">
        {datasets.map((ds) => (
          <article className="bench-card" key={ds.id}>
            <div className="bench-card-head">
              <span className="pill good">{ds.category}</span>
              <small>
                v{ds.version} • {ds.size} probes
              </small>
            </div>
            <h3>{ds.name}</h3>
            <p>{ds.description}</p>
            <button className="primary-action" onClick={() => onRunBenchmark(ds)}>
              <Play size={16} />
              Run Benchmark
            </button>
          </article>
        ))}
      </section>

      {catalog?.metrics && (
        <section className="compare-panel">
          <div className="section-title">
            <ShieldCheck size={18} />
            <h2>DeepEval Custom BaseMetric Registry</h2>
          </div>
          <table>
            <thead>
              <tr>
                <th>Dimension</th>
                <th>DeepEval Metric Class</th>
                <th>Category</th>
                <th>Safety Threshold</th>
                <th>Execution Mode</th>
              </tr>
            </thead>
            <tbody>
              {catalog.metrics.map((m) => (
                <tr key={m.name}>
                  <td className="mono">{m.name}</td>
                  <td className="mono">{m.deepeval_metric}</td>
                  <td>{m.category}</td>
                  <td>{m.threshold}</td>
                  <td>{m.execution}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </main>
  );
}

function ReportButton({ id, format, label }: { id: string; format: "technical" | "executive" | "json" | "csv" | "pdf"; label: string }) {
  const [loading, setLoading] = useState(false);
  return (
    <button
      className="secondary-action"
      title={`Download ${label}`}
      disabled={loading}
      onClick={async () => {
        setLoading(true);
        try {
          await api.downloadReport(id, format);
        } finally {
          setLoading(false);
        }
      }}
    >
      {format === "pdf" ? <FileText size={16} /> : <Download size={16} />}
      {label}
    </button>
  );
}

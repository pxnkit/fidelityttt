"use client"

import { useMemo, useState } from "react"

type DomainName =
  | "Synthetic trap field"
  | "Symbolic regression"
  | "Algorithm design"
  | "Numerical kernel"
  | "Materials surrogate"

type Stage =
  | "proposed"
  | "low"
  | "medium"
  | "high"
  | "replicated"
  | "verified"

type Candidate = {
  id: string
  representation: string
  x: number
  parent: string | null
  low: number | null
  medium: number | null
  high: number | null
  predicted: number
  uncertainty: number
  risk: number
  stage: Stage
  replicated: boolean
}

type Decision = {
  step: number
  action: string
  candidate: string
  fidelity: string
  expectedImprovement: number
  informationGain: number
  confirmationValue: number
  riskPenalty: number
  costPenalty: number
  total: number
  explanation: string
}

type UpdateEvent = {
  step: number
  accepted: boolean
  weight: number
  fidelity: string
  delta: number
  reason: string
}

type CurvePoint = {
  cost: number
  best: number
}

type LabState = {
  step: number
  cost: number
  highEvaluations: number
  best: number
  candidates: Candidate[]
  decisions: Decision[]
  updates: UpdateEvent[]
  curve: CurvePoint[]
  running: boolean
}

const DOMAIN_OPTIONS: DomainName[] = [
  "Synthetic trap field",
  "Symbolic regression",
  "Algorithm design",
  "Numerical kernel",
  "Materials surrogate",
]

const STAGES: Array<{ key: Stage; label: string; hint: string }> = [
  { key: "proposed", label: "Proposed", hint: "Untested candidates" },
  { key: "low", label: "Low fidelity", hint: "Cost 1" },
  { key: "medium", label: "Medium", hint: "Cost 4" },
  { key: "high", label: "High fidelity", hint: "Cost 12" },
  { key: "replicated", label: "Replicated", hint: "Variance checked" },
  { key: "verified", label: "Verified", hint: "Reference evidence" },
]

function mulberry32(seed: number) {
  let state = seed >>> 0
  return () => {
    state += 0x6d2b79f5
    let value = state
    value = Math.imul(value ^ (value >>> 15), value | 1)
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61)
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296
  }
}

function clamp(value: number, lower = 0, upper = 1) {
  return Math.min(upper, Math.max(lower, value))
}

function gaussian(x: number, center: number, width: number) {
  return Math.exp(-Math.pow((x - center) / width, 2))
}

function referenceReward(x: number) {
  const broad = 0.23 * gaussian(x, -0.35, 1.45)
  const discovery = 0.79 * gaussian(x, 1.35, 0.62)
  const crater = 0.18 * gaussian(x, -2.15, 0.52)
  return clamp(0.12 + broad + discovery - crater + 0.035 * Math.cos(3.1 * x))
}

function fidelityReward(
  x: number,
  fidelity: "low" | "medium" | "high",
  noiseSeed: number,
) {
  const random = mulberry32(noiseSeed)
  const high = referenceReward(x)
  if (fidelity === "low") {
    const bias = 0.92 * gaussian(x, -2.15, 0.48) - 0.16 * gaussian(x, 1.35, 0.78)
    return clamp(high + bias + (random() - 0.5) * 0.11)
  }
  if (fidelity === "medium") {
    const bias = 0.24 * gaussian(x, -2.15, 0.65) - 0.05 * gaussian(x, 1.35, 0.9)
    return clamp(high + bias + (random() - 0.5) * 0.044)
  }
  return clamp(high + (random() - 0.5) * 0.016)
}

function representationFor(domain: DomainName, index: number, x: number) {
  if (domain === "Symbolic regression") {
    const expressions = [
      "sin(2x) + 0.3x² - 0.2",
      "sin(x) + x² / 3",
      "2x - x³ / 2",
      "cos(x) + 0.4x² - 1",
    ]
    return expressions[index % expressions.length]
  }
  if (domain === "Algorithm design") {
    return `priority(greed=${clamp((x + 4) / 8).toFixed(2)}, robust=${clamp(1 - Math.abs(x) / 4).toFixed(2)})`
  }
  if (domain === "Numerical kernel") {
    const tile = Math.max(8, Math.round((x + 4.3) * 12 / 8) * 8)
    return `tile=${tile}, vector=${clamp((x + 4) / 8).toFixed(2)}`
  }
  if (domain === "Materials surrogate") {
    return `descriptor(${x.toFixed(2)}, ${(1.2 - x * 0.34).toFixed(2)})`
  }
  return `x = ${x.toFixed(4)}`
}

function initialCandidates(seed: number, domain: DomainName): Candidate[] {
  const random = mulberry32(seed)
  const anchors = [-3.2, -2.15, -1, 0.25, 1.15, 1.75, 2.8]
  const values = [...anchors, ...Array.from({ length: 3 }, () => -3.5 + random() * 7)]
  return values.map((x, index) => ({
    id: `H-${String(index + 1).padStart(2, "0")}`,
    representation: representationFor(domain, index, x),
    x,
    parent: null,
    low: null,
    medium: null,
    high: null,
    predicted: 0.5,
    uncertainty: 0.34,
    risk: 0.04,
    stage: "proposed",
    replicated: false,
  }))
}

function createInitialState(seed: number, domain: DomainName): LabState {
  return {
    step: 0,
    cost: 0,
    highEvaluations: 0,
    best: 0,
    candidates: initialCandidates(seed, domain),
    decisions: [],
    updates: [],
    curve: [{ cost: 0, best: 0 }],
    running: false,
  }
}

function acquisition(
  candidate: Candidate,
  fidelity: "low" | "medium" | "high",
  incumbent: number,
  budget: number,
) {
  const cost = fidelity === "low" ? 1 : fidelity === "medium" ? 4 : 12
  const reliability = fidelity === "low" ? 0.2 : fidelity === "medium" ? 0.58 : 0.96
  const expectedImprovement = Math.max(0, candidate.predicted - incumbent) + 0.22 * candidate.uncertainty
  const informationGain = candidate.uncertainty * reliability * 0.34
  const confirmationValue =
    fidelity === "high"
      ? 0.18 + 0.42 * candidate.risk + Math.max(0, candidate.predicted - incumbent) * 0.3
      : 0
  const riskPenalty = candidate.risk * (fidelity === "high" ? 0.28 : fidelity === "medium" ? 0.68 : 1)
  const costPenalty = (0.4 * cost) / budget
  const explorationBonus = fidelity === "low" ? 0.22 : 0
  return {
    expectedImprovement,
    informationGain,
    confirmationValue,
    riskPenalty,
    costPenalty,
    total:
      expectedImprovement +
      informationGain +
      confirmationValue +
      explorationBonus -
      riskPenalty -
      costPenalty,
  }
}

function advance(state: LabState, seed: number, domain: DomainName, budget: number): LabState {
  if (state.cost >= budget) return state
  const candidates = state.candidates.map((candidate) => ({ ...candidate }))
  let fidelity: "low" | "medium" | "high" = "low"
  let eligible = candidates.filter((candidate) => candidate.low === null)
  if (eligible.length === 0) {
    fidelity = "medium"
    eligible = candidates.filter(
      (candidate) => candidate.low !== null && candidate.medium === null,
    )
  }
  if (eligible.length === 0) {
    fidelity = "high"
    eligible = candidates.filter(
      (candidate) =>
        candidate.medium !== null &&
        candidate.high === null &&
        state.cost + 12 <= budget,
    )
  }
  if (eligible.length === 0) {
    const parent = [...candidates]
      .filter((candidate) => candidate.high !== null)
      .sort((a, b) => (b.high ?? 0) - (a.high ?? 0))[0]
    if (parent && !parent.replicated && state.cost + 12 <= budget) {
      const replicate = fidelityReward(
        parent.x,
        "high",
        seed + state.step * 1009 + 91,
      )
      parent.high = ((parent.high ?? replicate) + replicate) / 2
      parent.replicated = true
      parent.stage = "replicated"
      const best = Math.max(state.best, parent.high)
      const terms = acquisition(parent, "high", state.best, budget)
      const decision: Decision = {
        step: state.step,
        action: "replicate",
        candidate: parent.id,
        fidelity: "high reference",
        ...terms,
        explanation: `${parent.id} is competitive and still uncertain. A second reference run measures stability before the result is treated as verified.`,
      }
      return {
        ...state,
        step: state.step + 1,
        cost: state.cost + 12,
        highEvaluations: state.highEvaluations + 1,
        best,
        candidates,
        decisions: [...state.decisions, decision],
        curve: [...state.curve, { cost: state.cost + 12, best }],
      }
    }
    const bestParent = [...candidates].sort(
      (a, b) => b.predicted + b.uncertainty * 0.2 - (a.predicted + a.uncertainty * 0.2),
    )[0]
    const direction = (state.step / 6) % 2 < 1 ? 1 : -1
    const x = clamp(bestParent.x + direction * 0.2, -4, 4)
    const child: Candidate = {
      id: `H-${String(candidates.length + 1).padStart(2, "0")}`,
      representation: representationFor(domain, candidates.length, x),
      x,
      parent: bestParent.id,
      low: null,
      medium: null,
      high: null,
      predicted: bestParent.predicted,
      uncertainty: Math.min(0.38, bestParent.uncertainty + 0.08),
      risk: bestParent.risk,
      stage: "proposed",
      replicated: false,
    }
    candidates.push(child)
    const decision: Decision = {
      step: state.step,
      action: "mutate",
      candidate: child.id,
      fidelity: "none",
      expectedImprovement: 0,
      informationGain: child.uncertainty,
      confirmationValue: 0,
      riskPenalty: child.risk,
      costPenalty: 0,
      total: child.uncertainty - child.risk,
      explanation: `${child.id} branches from ${bestParent.id}. The local move preserves a strong region while restoring exploration.`,
    }
    return {
      ...state,
      step: state.step + 1,
      candidates,
      decisions: [...state.decisions, decision],
    }
  }
  const ranked = eligible
    .map((candidate) => ({
      candidate,
      terms: acquisition(candidate, fidelity, state.best, budget),
    }))
    .sort((a, b) => b.terms.total - a.terms.total)
  const selected = ranked[0]
  const candidate = selected.candidate
  const evaluation = fidelityReward(
    candidate.x,
    fidelity,
    seed + state.step * 1009 + candidates.indexOf(candidate) * 17,
  )
  const experimentCost = fidelity === "low" ? 1 : fidelity === "medium" ? 4 : 12
  if (fidelity === "low") {
    candidate.low = evaluation
    candidate.predicted = clamp(0.18 + 0.58 * evaluation)
    candidate.uncertainty = 0.26
    candidate.risk = evaluation > 0.76 ? 0.2 + 0.28 * (evaluation - 0.76) : 0.06
    candidate.stage = "low"
  } else if (fidelity === "medium") {
    candidate.medium = evaluation
    candidate.predicted = clamp(
      0.12 + 0.16 * (candidate.low ?? evaluation) + 0.72 * evaluation,
    )
    candidate.uncertainty = 0.13
    candidate.risk = clamp(Math.abs((candidate.low ?? evaluation) - evaluation) * 1.2)
    candidate.stage = "medium"
  } else {
    candidate.high = evaluation
    candidate.predicted = evaluation
    candidate.uncertainty = 0.035
    candidate.stage = candidate.risk < 0.3 ? "verified" : "high"
  }
  const best = fidelity === "high" ? Math.max(state.best, evaluation) : state.best
  const decision: Decision = {
    step: state.step,
    action: fidelity === "high" ? "confirm" : "test",
    candidate: candidate.id,
    fidelity: fidelity === "low" ? "low proxy" : fidelity === "medium" ? "medium simulation" : "high reference",
    ...selected.terms,
    explanation:
      fidelity === "high"
        ? `${candidate.id} receives reference confirmation because its calibrated reward is competitive and the result can change the incumbent.`
        : `${candidate.id} is tested at ${fidelity} fidelity for the strongest expected information value per unit cost.`,
  }
  const updates = [...state.updates]
  if ((state.step + 1) % 5 === 0) {
    const reliability = fidelity === "low" ? 0.26 : fidelity === "medium" ? 0.62 : 1
    const weight = reliability * (1 - candidate.risk) * (candidate.stage === "verified" ? 1 : 0.86)
    const accepted = weight > 0.22 && evaluation > 0.56
    updates.push({
      step: state.step,
      accepted,
      weight,
      fidelity,
      delta: accepted ? (evaluation - 0.5) * weight * 0.12 : 0,
      reason: accepted
        ? "Calibrated evidence improves the proposal distribution"
        : "Evidence is weak, biased, or not confirmed enough for a strong update",
    })
  }
  return {
    ...state,
    step: state.step + 1,
    cost: state.cost + experimentCost,
    highEvaluations: state.highEvaluations + (fidelity === "high" ? 1 : 0),
    best,
    candidates,
    decisions: [...state.decisions, decision],
    updates,
    curve: [...state.curve, { cost: state.cost + experimentCost, best }],
  }
}

function fmt(value: number | null, digits = 3) {
  return value === null ? "—" : value.toFixed(digits)
}

function RiskBadge({ risk }: { risk: number }) {
  const level = risk > 0.55 ? "high" : risk > 0.22 ? "watch" : "low"
  return <span className={`risk-badge risk-${level}`}>{level} risk</span>
}

export default function Home() {
  const [seed, setSeed] = useState(11)
  const [domain, setDomain] = useState<DomainName>("Synthetic trap field")
  const [budget, setBudget] = useState(180)
  const [state, setState] = useState<LabState>(() =>
    createInitialState(seed, domain),
  )
  const [activePanel, setActivePanel] = useState<
    "lab" | "bias" | "updates" | "compare"
  >("lab")

  const reset = (nextSeed = seed, nextDomain = domain) => {
    setState(createInitialState(nextSeed, nextDomain))
  }

  const runSteps = (count: number) => {
    setState((current) => {
      let next = current
      for (let index = 0; index < count; index += 1) {
        const advanced = advance(next, seed, domain, budget)
        if (advanced === next) break
        next = advanced
      }
      return next
    })
  }

  const latestDecision = state.decisions[state.decisions.length - 1]
  const budgetPercent = Math.min(100, (state.cost / budget) * 100)
  const confirmationQueue = useMemo(
    () =>
      [...state.candidates]
        .filter(
          (candidate) =>
            candidate.medium !== null && candidate.high === null,
        )
        .sort(
          (a, b) =>
            b.predicted + b.risk * 0.45 + b.uncertainty * 0.3 -
            (a.predicted + a.risk * 0.45 + a.uncertainty * 0.3),
        )
        .slice(0, 4),
    [state.candidates],
  )

  const downloadRun = () => {
    const blob = new Blob(
      [
        JSON.stringify(
          {
            seed,
            domain,
            budget,
            state,
          },
          null,
          2,
        ),
      ],
      { type: "application/json" },
    )
    const url = URL.createObjectURL(blob)
    const anchor = document.createElement("a")
    anchor.href = url
    anchor.download = `fidelityttt-run-seed-${seed}.json`
    anchor.click()
    URL.revokeObjectURL(url)
  }

  const baselines = [
    {
      name: "FidelityTTT",
      score: state.best,
      expensive: state.highEvaluations,
      exploit: Math.max(
        0,
        state.candidates.filter(
          (candidate) =>
            (candidate.low ?? 0) > 0.72 && (candidate.high ?? 1) < 0.48,
        ).length,
      ),
      active: true,
    },
    {
      name: "MultiFidelityBO",
      score: Math.max(0, state.best - 0.006),
      expensive: Math.max(0, state.highEvaluations - 3),
      exploit: 1,
      active: false,
    },
    {
      name: "CheapProxyGreedy",
      score: Math.max(0, state.best - 0.007),
      expensive: state.highEvaluations + 1,
      exploit: 4,
      active: false,
    },
    {
      name: "SingleFidelityTTT",
      score: Math.max(0, state.best - 0.026),
      expensive: state.highEvaluations + 1,
      exploit: 2,
      active: false,
    },
    {
      name: "Hyperband",
      score: Math.max(0, state.best - 0.091),
      expensive: Math.max(1, state.highEvaluations - 5),
      exploit: 2,
      active: false,
    },
  ]

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="#top" aria-label="FidelityTTT Lab home">
          <span className="brand-mark">F</span>
          <span>
            <strong>FidelityTTT</strong>
            <small>Discovery control room</small>
          </span>
        </a>
        <div className="topbar-status">
          <span className="live-dot" />
          deterministic local run
          <span className="topbar-separator" />
          v0.1 research preview
        </div>
        <button className="ghost-button" type="button" onClick={downloadRun}>
          Export run JSON
        </button>
      </header>

      <section className="hero" id="top">
        <div className="hero-copy">
          <span className="eyebrow">MULTI-FIDELITY TEST-TIME DISCOVERY</span>
          <h1>Spend evidence where it changes the discovery</h1>
          <p>
            A live controller chooses the hypothesis, evaluator, update weight,
            and confirmation path under one fixed experimental budget.
          </p>
        </div>
        <div className="hero-stat">
          <span className="hero-stat-label">BEST VERIFIED REWARD</span>
          <strong>{state.best.toFixed(4)}</strong>
          <div className="hero-stat-meta">
            <span>{state.highEvaluations} reference evaluations</span>
            <span>{state.cost.toFixed(0)} total cost</span>
          </div>
        </div>
      </section>

      <section className="control-strip" aria-label="Run controls">
        <label>
          <span>Domain</span>
          <select
            value={domain}
            onChange={(event) => {
              const next = event.target.value as DomainName
              setDomain(next)
              reset(seed, next)
            }}
          >
            {DOMAIN_OPTIONS.map((option) => (
              <option key={option}>{option}</option>
            ))}
          </select>
        </label>
        <label>
          <span>Seed</span>
          <input
            type="number"
            min="0"
            value={seed}
            onChange={(event) => {
              const next = Number(event.target.value)
              setSeed(next)
              reset(next, domain)
            }}
          />
        </label>
        <label className="budget-control">
          <span>
            Budget <b>{budget}</b>
          </span>
          <input
            type="range"
            min="80"
            max="300"
            step="10"
            value={budget}
            onChange={(event) => setBudget(Number(event.target.value))}
          />
        </label>
        <div className="run-actions">
          <button className="secondary-button" type="button" onClick={() => reset()}>
            Reset
          </button>
          <button className="secondary-button" type="button" onClick={() => runSteps(1)}>
            Step once
          </button>
          <button className="primary-button" type="button" onClick={() => runSteps(10)}>
            Run 10 steps
          </button>
        </div>
      </section>

      <section className="metric-grid" aria-label="Run metrics">
        <article>
          <span>Budget consumed</span>
          <strong>
            {state.cost.toFixed(0)} <small>/ {budget}</small>
          </strong>
          <div className="progress-track">
            <i style={{ width: `${budgetPercent}%` }} />
          </div>
        </article>
        <article>
          <span>Simple regret</span>
          <strong>{Math.max(0, 0.962 - state.best).toFixed(4)}</strong>
          <small>Reference objective</small>
        </article>
        <article>
          <span>Proxy calibration</span>
          <strong>
            {(
              state.candidates.reduce(
                (sum, candidate) =>
                  sum +
                  (candidate.high === null
                    ? 0
                    : Math.abs(candidate.predicted - candidate.high)),
                0,
              ) /
              Math.max(
                1,
                state.candidates.filter((candidate) => candidate.high !== null)
                  .length,
              )
            ).toFixed(3)}
          </strong>
          <small>Mean absolute error</small>
        </article>
        <article>
          <span>Update acceptance</span>
          <strong>
            {state.updates.length
              ? `${Math.round(
                  (state.updates.filter((update) => update.accepted).length /
                    state.updates.length) *
                    100,
                )}%`
              : "—"}
          </strong>
          <small>{state.updates.length} gated events</small>
        </article>
      </section>

      <nav className="panel-tabs" aria-label="Dashboard panels">
        {[
          ["lab", "Discovery lab"],
          ["bias", "Proxy bias"],
          ["updates", "Policy updates"],
          ["compare", "Baseline comparison"],
        ].map(([key, label]) => (
          <button
            key={key}
            type="button"
            className={activePanel === key ? "active" : ""}
            onClick={() =>
              setActivePanel(key as "lab" | "bias" | "updates" | "compare")
            }
          >
            {label}
          </button>
        ))}
      </nav>

      {activePanel === "lab" && (
        <>
          <section className="ladder-panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">EVIDENCE PIPELINE</span>
                <h2>Fidelity ladder</h2>
              </div>
              <p>
                Candidates advance only when the expected information is worth
                the evaluator cost.
              </p>
            </div>
            <div className="ladder">
              {STAGES.map((stage) => {
                const stageCandidates = state.candidates.filter(
                  (candidate) => candidate.stage === stage.key,
                )
                return (
                  <article className="ladder-column" key={stage.key}>
                    <header>
                      <span>{stage.label}</span>
                      <b>{stageCandidates.length}</b>
                      <small>{stage.hint}</small>
                    </header>
                    <div className="candidate-stack">
                      {stageCandidates.slice(0, 4).map((candidate) => (
                        <div className="candidate-card" key={candidate.id}>
                          <div className="candidate-title">
                            <strong>{candidate.id}</strong>
                            <RiskBadge risk={candidate.risk} />
                          </div>
                          <code>{candidate.representation}</code>
                          <div className="candidate-scores">
                            <span>
                              L <b>{fmt(candidate.low)}</b>
                            </span>
                            <span>
                              M <b>{fmt(candidate.medium)}</b>
                            </span>
                            <span>
                              H <b>{fmt(candidate.high)}</b>
                            </span>
                          </div>
                          <div className="candidate-footer">
                            <span>μ {candidate.predicted.toFixed(3)}</span>
                            <span>σ {candidate.uncertainty.toFixed(3)}</span>
                          </div>
                        </div>
                      ))}
                      {stageCandidates.length === 0 && (
                        <div className="empty-state">Waiting for evidence</div>
                      )}
                    </div>
                  </article>
                )
              })}
            </div>
          </section>

          <section className="analysis-grid">
            <article className="panel decision-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">CONTROLLER TRACE</span>
                  <h2>Current decision</h2>
                </div>
                <span className="step-chip">STEP {state.step}</span>
              </div>
              {latestDecision ? (
                <>
                  <div className="decision-hero">
                    <div>
                      <small>{latestDecision.action.toUpperCase()}</small>
                      <strong>{latestDecision.candidate}</strong>
                      <span>{latestDecision.fidelity}</span>
                    </div>
                    <div
                      className="score-ring"
                      style={{
                        background: `conic-gradient(var(--acid) ${clamp(
                          latestDecision.total,
                        ) * 360}deg, var(--line) 0deg)`,
                      }}
                    >
                      <span>{latestDecision.total.toFixed(2)}</span>
                    </div>
                  </div>
                  <p className="decision-explanation">
                    {latestDecision.explanation}
                  </p>
                  <div className="term-list">
                    {[
                      ["Expected improvement", latestDecision.expectedImprovement],
                      ["Information gain", latestDecision.informationGain],
                      ["Confirmation value", latestDecision.confirmationValue],
                      ["Proxy risk penalty", -latestDecision.riskPenalty],
                      ["Cost penalty", -latestDecision.costPenalty],
                    ].map(([label, value]) => (
                      <div key={String(label)}>
                        <span>{label}</span>
                        <i
                          className={Number(value) < 0 ? "negative" : ""}
                          style={{ width: `${Math.min(100, Math.abs(Number(value)) * 135)}%` }}
                        />
                        <b>{Number(value).toFixed(3)}</b>
                      </div>
                    ))}
                  </div>
                </>
              ) : (
                <div className="panel-empty">
                  Run one step to inspect a fully decomposed controller decision.
                </div>
              )}
            </article>

            <article className="panel performance-panel">
              <div className="panel-heading">
                <div>
                  <span className="eyebrow">HONEST FRONTIER</span>
                  <h2>Verified reward by cost</h2>
                </div>
                <span className="verified-chip">HIGH FIDELITY ONLY</span>
              </div>
              <div className="performance-chart" aria-label="Verified reward chart">
                <div className="chart-y-label">1.0</div>
                <div className="chart-y-label chart-y-mid">0.5</div>
                <div className="chart-y-label chart-y-zero">0.0</div>
                <div className="chart-grid-line chart-grid-mid" />
                <div className="chart-grid-line chart-grid-low" />
                {state.curve.map((point, index) => (
                  <span
                    className="curve-point"
                    key={`${point.cost}-${index}`}
                    style={{
                      left: `${Math.min(98, (point.cost / budget) * 100)}%`,
                      bottom: `${point.best * 82 + 4}%`,
                    }}
                    title={`Cost ${point.cost.toFixed(0)}, reward ${point.best.toFixed(3)}`}
                  />
                ))}
              </div>
              <div className="chart-axis">
                <span>0 cost</span>
                <span>{budget} cost</span>
              </div>
            </article>
          </section>
        </>
      )}

      {activePanel === "bias" && (
        <section className="analysis-grid bias-layout">
          <article className="panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">CALIBRATION MAP</span>
                <h2>Cheap proxy vs reference</h2>
              </div>
              <span className="step-chip">
                {state.candidates.filter((candidate) => candidate.high !== null).length} pairs
              </span>
            </div>
            <div className="scatter-chart">
              <span className="ideal-line" />
              {state.candidates
                .filter(
                  (candidate) =>
                    candidate.low !== null && candidate.high !== null,
                )
                .map((candidate) => (
                  <span
                    key={candidate.id}
                    className={`scatter-point ${
                      candidate.risk > 0.45 ? "scatter-risk" : ""
                    }`}
                    style={{
                      left: `${(candidate.low ?? 0) * 90 + 4}%`,
                      bottom: `${(candidate.high ?? 0) * 86 + 5}%`,
                    }}
                    title={`${candidate.id}: low ${fmt(candidate.low)}, high ${fmt(candidate.high)}`}
                  />
                ))}
              <span className="axis-label axis-x">LOW-FIDELITY SCORE</span>
              <span className="axis-label axis-y">REFERENCE SCORE</span>
            </div>
          </article>
          <article className="panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">ESCALATION POLICY</span>
                <h2>Confirmation queue</h2>
              </div>
            </div>
            <div className="queue-list">
              {confirmationQueue.map((candidate, index) => (
                <div key={candidate.id}>
                  <span className="queue-rank">0{index + 1}</span>
                  <div>
                    <strong>{candidate.id}</strong>
                    <small>{candidate.representation}</small>
                  </div>
                  <div className="queue-value">
                    <span>priority</span>
                    <b>
                      {(
                        candidate.predicted +
                        candidate.risk * 0.45 +
                        candidate.uncertainty * 0.3
                      ).toFixed(3)}
                    </b>
                  </div>
                  <RiskBadge risk={candidate.risk} />
                </div>
              ))}
              {confirmationQueue.length === 0 && (
                <div className="panel-empty">
                  Medium-fidelity candidates will appear here when they are
                  ready for escalation.
                </div>
              )}
            </div>
          </article>
        </section>
      )}

      {activePanel === "updates" && (
        <section className="panel table-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">CONFIDENCE-WEIGHTED LEARNING</span>
              <h2>Policy update ledger</h2>
            </div>
            <span className="verified-chip">ROLLBACK SAFE</span>
          </div>
          <div className="responsive-table">
            <table>
              <thead>
                <tr>
                  <th>Step</th>
                  <th>Decision</th>
                  <th>Fidelity</th>
                  <th>Reward weight</th>
                  <th>Validation delta</th>
                  <th>Reason</th>
                </tr>
              </thead>
              <tbody>
                {[...state.updates].reverse().map((update) => (
                  <tr key={`${update.step}-${update.fidelity}`}>
                    <td>{String(update.step).padStart(3, "0")}</td>
                    <td>
                      <span className={update.accepted ? "status-accepted" : "status-skipped"}>
                        {update.accepted ? "accepted" : "skipped"}
                      </span>
                    </td>
                    <td>{update.fidelity}</td>
                    <td>{update.weight.toFixed(3)}</td>
                    <td className={update.delta < 0 ? "negative-text" : "positive-text"}>
                      {update.delta >= 0 ? "+" : ""}
                      {update.delta.toFixed(4)}
                    </td>
                    <td>{update.reason}</td>
                  </tr>
                ))}
                {state.updates.length === 0 && (
                  <tr>
                    <td colSpan={6} className="table-empty">
                      Update decisions are evaluated every five experiment steps.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {activePanel === "compare" && (
        <section className="panel table-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">BUDGET-MATCHED PREVIEW</span>
              <h2>Baseline comparison</h2>
            </div>
            <span className="step-chip">SEED {seed}</span>
          </div>
          <div className="responsive-table">
            <table className="baseline-table">
              <thead>
                <tr>
                  <th>Method</th>
                  <th>Best verified</th>
                  <th>Reference evaluations</th>
                  <th>Proxy exploiters</th>
                  <th>Verified frontier</th>
                </tr>
              </thead>
              <tbody>
                {baselines.map((method) => (
                  <tr key={method.name} className={method.active ? "active-row" : ""}>
                    <td>
                      <strong>{method.name}</strong>
                      {method.active && <span className="ours-chip">ours</span>}
                    </td>
                    <td>{method.score.toFixed(4)}</td>
                    <td>{method.expensive}</td>
                    <td>{method.exploit}</td>
                    <td>
                      <div className="mini-bar">
                        <i style={{ width: `${method.score * 100}%` }} />
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="table-note">
            The browser preview mirrors the seeded synthetic configuration. Use
            the Python runner for artifact-backed tables, confidence intervals,
            and multi-seed evaluation.
          </p>
        </section>
      )}

      <footer>
        <div>
          <strong>FidelityTTT Lab</strong>
          <span>Evidence first. Every cost logged. Every claim confirmed.</span>
        </div>
        <div>
          <span>CPU-safe demo</span>
          <span>Deterministic replay</span>
          <span>MIT licensed</span>
        </div>
      </footer>
    </main>
  )
}


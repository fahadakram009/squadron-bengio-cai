# Conversational SRE Reliability Dossier (`sre_reliability_dossier.md`)

> **Mission 14 — Part 3: Data & Payload Specialist (Starter Template — Ideas Only)**  
> *"100% is the wrong reliability target for basically everything. Conversations can fail, and at scale, some are failing all the time."* — Grounded in Google SRE (`sre.google/books/`) & *Towards a Science of AI Agent Reliability* (`arXiv:2602.16666`).

---

## 1. Conversational Service Level Indicators (SLIs)

Define **at least 3** quantitative SLIs tailored to your squadron's capstone conversational agent (go beyond `HTTP 200 OK`!):

| SLI ID | Indicator Name | Exact Mathematical Formula | Telemetry Source / Measurement Method |
| :--- | :--- | :--- | :--- |
| `SLI-1` | Grounded Citation Rate | $\frac{\text{Responses with Verified Grounding Citations}}{\text{Total Factual Responses}}$ | `[TODO: How does your harness measure this?]` |
| `SLI-2` | P95 Time-To-First-Token (TTFT) | `[TODO: e.g., 95th percentile latency from request to token 1]` | `[TODO: OpenTelemetry gen_ai.* span or timer]` |
| `SLI-3` | Tool-Schema Validity Rate | `[TODO: Valid JSON-schema tool calls / Total tool calls]` | `[TODO: Schema validator / MCP middleware]` |
| `SLI-4` *(Optional)* | `[TODO: e.g., Semantic Entropy Abstention Accuracy]` | `[TODO: Formula]` | `[TODO: Measurement method]` |

---

## 2. Service Level Objectives (SLOs) & 30-Day Error Budget Policy

*(Remember: `100.0%` is forbidden! Pick realistic targets and compute $\text{Error Budget} = 1 - \text{SLO}$.)*

| SLI ID | 30-Day Target SLO | 30-Day Error Budget | Allowed Failures (per 10,000 turns) | Burn-Rate Alert Threshold |
| :--- | :---: | :---: | :---: | :--- |
| `SLI-1` | `[TODO: e.g., 98.5%]` | `[TODO: e.g., 1.5%]` | `[TODO: 150]` | `[TODO: e.g., >25% budget burned in 24h]` |
| `SLI-2` | `[TODO: e.g., 99.0% < 800ms]` | `[TODO: e.g., 1.0%]` | `[TODO: 100]` | `[TODO: Trigger L1 degradation]` |
| `SLI-3` | `[TODO: e.g., 99.5%]` | `[TODO: e.g., 0.5%]` | `[TODO: 50]` | `[TODO: Freeze prompt/tool deployments]` |

### Error-Budget Exhaustion Policy
- **When remaining Error Budget > 20%:** `[TODO: Normal release cadence & multi-agent swarm enabled]`
- **When remaining Error Budget <= 20% (Warning):** `[TODO: Freeze non-critical prompt changes; engage L1 fallback]`
- **When remaining Error Budget == 0% (Exhausted):** `[TODO: Trip L2 circuit breaker; divert engineering sprint to reliability hardening]`

---

## 3. Graceful Degradation Ladder (Synced with `circuit_breaker.py`)

| Level | Mode | Trigger Condition | Capabilities Preserved | Capabilities Shed |
| :---: | :--- | :--- | :--- | :--- |
| **L0** | Full Multi-Agent Swarm | Healthy Error Budget (`> 20%`) | `[TODO]` | None |
| **L1** | Single-Model Strict RAG | Warning Burn (`<= 20%`) | `[TODO]` | `[TODO: e.g., Multi-turn debate swarm]` |
| **L2** | Deterministic FST / Human Handoff | Exhausted Budget (`0%`) | `[TODO: Safe static fallback & HITL escalation]` | `[TODO: Autonomous tool planning]` |

---

## 4. Blameless Postmortem (Real Observed Failure)

Document **one real hallucination, routing loop, tool timeout, or schema failure** observed during your squadron's capstone testing. Focus on *systemic causes* rather than blaming an individual engineer.

- **Incident ID & Date:** `[TODO: e.g., INC-14-01 | 2026-12-XX]`
- **Severity & Error-Budget Impact:** `[TODO: % of 30-day budget consumed, affected SLI(s)]`
- **Timeline (UTC):**
  - `T+00m`: `[TODO: Triggering user prompt or anomaly]`
  - `T+02m`: `[TODO: Detection via SLI telemetry]`
  - `T+05m`: `[TODO: Mitigation / circuit-breaker transition]`
- **Root Cause (Systemic, Not Personal):** `[TODO: Explain the architectural, timeout, or prompt-contract gap that allowed the failure.]`
- **Action Items (Toil Reduction & Hardening):**
  1. `[TODO: Concrete engineering fix + owner]`
  2. `[TODO: Automated regression eval added to CI]`
- **Reflection (*"Living the Questions"* — Rilke / Blank-Edelman):** `[TODO: 2–3 sentences on what open reliability question this incident revealed for your system.]`

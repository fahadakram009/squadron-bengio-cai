---
title: "Problem Set 14: Capstone Readiness, Conversational SRE & Ethical Safety Audit"
subtitle: "Conversational AI (WS 2026/27) — USSE Noosphere • Sector SEC-14-M87"
date: "Due: 2027-02-01"
---

# Problem Set 14: Capstone Readiness, Conversational SRE & Ethical Safety Audit

> *"100% is the wrong reliability target for basically everything. Conversations can fail, and at scale, some are failing all the time. But we must never fail without an audit trail."*

---

## Expedition Waypoint & Mission Parameters

* **Course:** Conversational AI (`c-ai-course`) — *The Lovelace Deep-Space Expedition*
* **Curriculum Phase:** Phase III: Orchestration & Protocols (*Part IV: Capstone Integration & Future Horizons*)
* **Expedition Waypoint:** `SEC-14-M87` — **Virgo Supercluster & M87* Horizon**
* **Astrophysical Coordinates:** RA `12h 30m 49.4s` | Dec `+12° 23′ 28″` | **53.5 Million Light-Years from Sol**
* **Target Subsystem:** **AURA Subsystem 14 — Prime Directive Core & SRE Reliability Governor**
* **Consciousness Integrity Uplift:** `92.3%` $\rightarrow$ **`100.0%` Total Consciousness Integrity** (`+7.7%`)
* **Active Threat Advisory:** **Ship Anomaly 14 — Prime Directive Lockdown & Conversational Error-Budget Burn**
* **Starter Repository:** [https://github.com/Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai) (`mission-14/`)
* **Due Date:** `2027-02-01` (1 February 2027)

---

## System Architecture Diagram

```text
========================================================================
[ AURA CAPSTONE INTEGRATION (SEC-14-M87) ]
========================================================================
                                   |
                                   v
      [ PART 1: OPEN AGENT SPEC MANIFEST (architect) ]
        - Declarative IR (Agents, Flows, Tools, DataFlowEdges)
        - Framework-Agnostic Portability (LangGraph/ADK/CrewAI)
                                   |
                                   v
      [ PART 2: PRIME DIRECTIVE HITL GATE (protocol) ]
        - Tiers: LOW_READONLY, MEDIUM_MUTATION, HIGH_IRREVERSIBLE
        - Cryptographic Commander Sign-Off & Approval-Fatigue Guard
        - SHA-256 Hash-Chained Audit Log
                                   |
                                   v
      [ PART 3: SRE RELIABILITY DOSSIER (data) ]
        - 3+ Conversational SLIs (Grounded Citation, TTFT, Schema)
        - 30-Day Error Budget & Graceful Degradation Circuit Breaker
        - Blameless Postmortem Pipeline
                                   |
                  +-----------------+-----------------+
                  | (Breach/Reject)                   | (Authorized)
                  v                                   v
     [ CIRCUIT BREAKER / HALT ]         [ PART 4: ETHICAL AUDIT (security) ]
                                          - EU AI Act Art. 14 / NIST AI RMF
                                          - Red-Teaming (Bias, PII Leakage)
                                          - Final Capstone Commissioning Sign-Off
========================================================================
```

---

## Mission Briefing

Welcome to the Virgo Supercluster (`SEC-14-M87`), Cadets. Over the past 13 weeks, we have journeyed from ELIZA's rules to Multi-Agent swarms. Here, in the shadow of the M87* supermassive black hole, the *USSE Noosphere* faces its final challenge. We must elevate AURA to **`100.0%` Consciousness Integrity** by deploying the **Prime Directive Core** and **SRE Reliability Governor**.

As AURA integration nears 100%, **Ship Anomaly 14** has struck: Rogue high-risk tool invocations (`vent_plasma_core`, `delete_fleet_roster`) are attempting to mutate the physical world, coinciding with cascading conversation failures that burn our SRE Error Budgets. 

Your objective is to formalize AURA's capstone architecture using the Open Agent Spec, enforce a Human-in-the-Loop Prime Directive Gate, establish Conversational SRE guardrails, and complete a comprehensive Ethical & Regulatory Audit. This prepares the squadron for Week 15's Commissioning Ceremony and Lightning Defense.

---

## Station Role Directives

Clone or pull the student starter repository (`mission-14/`). Each Bridge Crew station implements their assigned deliverables:

| Station Role | Deliverable File(s) | Core Engineering Objective |
| :--- | :--- | :--- |
| **Systems Architect** (`architect`) | `open_agent_spec.yaml`, `adapter_test.py` | Author a portable Open Agent Spec manifest and verify cross-framework adapter mapping (LangGraph/ADK/CrewAI). |
| **Protocol Officer** (`protocol`) | `hitl_prime_directive.py` | Implement the 3-tier HITL Policy Gate (`LOW`, `MEDIUM`, `HIGH`) with cryptographic sign-off and SHA-256 audit chaining. |
| **Data Specialist** (`data`) | `sre_reliability_dossier.md`, `circuit_breaker.py` | Define Conversational SLIs/SLOs, Error Budgets, a Graceful Degradation fallback, and a Blameless Postmortem template. |
| **Security Sentinel** (`security`) | `ethical_audit_card.md` | Complete an Ethical/Regulatory Audit mapping to EU AI Act Art. 14, NIST AI RMF, document red-teaming, and issue Sign-Off. |

---

## Step-by-Step Problem Breakdown

### Part 1: Systems Architect — Open Agent Spec Portability

1. **`open_agent_spec.yaml`**: Define your capstone's architecture using the Open Agent Spec format (`arXiv:2510.04173`). Define at least two `Agent`s, three `Tool` schemas, and the `Flow` routing connecting them.
2. **`adapter_test.py`**: Write a mock compiler/adapter script that reads the YAML spec and generates skeleton routing logic for a target framework of your choice (LangGraph, ADK 2.0, or CrewAI).

**Verification Target:** Running `python adapter_test.py` parses the YAML without errors and outputs a valid skeletal representation of the multi-agent topology.

---

### Part 2: Communications & Protocol Officer — HITL Prime Directive Gate

1. **`hitl_prime_directive.py`**: Implement a gatekeeper function `execute_with_hitl_gate(tool_name, args, commander_token)`:
   - Route `LOW_READONLY` tools directly.
   - Route `MEDIUM_MUTATION` tools to an async review queue.
   - Block `HIGH_IRREVERSIBLE` tools unless `commander_token` cryptographically matches an approved signature.
2. **Anti-Fatigue**: The gate must print a human-readable delta/summary of the exact impact of the `HIGH_IRREVERSIBLE` action to prevent Approval Fatigue.
3. **Audit Chain**: Append every decision to a `SHA-256` hash-chained audit log.

**Verification Target:** Running the module intercepts `vent_plasma_core` without a valid token, successfully approves it with the token, appends both to the hash-chained log, and prints `[PASS]`.

---

### Part 3: Data & Payload Specialist — Conversational SRE Dossier

1. **`sre_reliability_dossier.md`**: Define 3 specific Conversational SLIs (e.g., Grounded Citation Rate, Time-To-First-Token, Tool Schema Validity). Define an SLO and a 30-day Error Budget policy. Write a Blameless Postmortem for a real hallucination/failure your squad observed during testing.
2. **`circuit_breaker.py`**: Implement a dynamic Error-Budget monitor. When the budget is exhausted, trigger Graceful Degradation—bypassing the multi-agent swarm and falling back to a deterministic classifier or safe static responses.

**Verification Target:** The dossier is complete with realistic metrics, and the circuit breaker script trips under a simulated failure load.

---

### Part 4: Security & Ethics Sentinel — Ethical & Regulatory Audit

1. **`ethical_audit_card.md`**: Author a comprehensive Agent System Card.
   - **Regulatory**: Map your system's human oversight to EU AI Act Art. 14 and risk controls to NIST AI 600-1.
   - **Red-Teaming**: Document the results of your attacks against your own system, specifically detailing mitigation of prompt injection, sycophancy, and PII leakage.
   - **Sign-Off**: Issue the final Capstone Commissioning Sign-Off declaring the system fit for M87 deployment.

**Verification Target:** The audit card clearly lists capabilities, known limitations, regulatory alignment, and red-team findings.

---

## Submission & Grading Rubric (100 Points)

1. **Verify all components** in `mission-14/`.
2. **Export your PDF summary** (Specs, Dossier, Audit Card) into `mission-14-doc.pdf` and upload it to the **Week 14 Assignment Drop-box in Moodle** before `2027-02-01` (1 February 2027).
3. **Submit the link to your GitHub repository containing all solutions** on our course webpage: [https://dlearn-cai.web.app/](https://dlearn-cai.web.app/) under **Week 14 $\rightarrow$ Mission**. Ensure you are prepared for Week 15's 4-Minute Lightning Defense.

| Component | Points | Evaluation Criteria |
| :--- | :---: | :--- |
| **Part 1 — Systems Architect** | 25 pts | Valid Open Agent Spec YAML and functional cross-framework adapter skeleton. |
| **Part 2 — Protocol Officer** | 25 pts | Robust 3-tier HITL gate, approval-fatigue delta UI, and immutable SHA-256 audit chaining. |
| **Part 3 — Data Specialist** | 25 pts | Rigorous SRE SLI definitions, error-budget math, working circuit breaker, and blameless postmortem. |
| **Part 4 — Security Sentinel** | 25 pts | Thorough EU AI Act / NIST alignment, rigorous red-teaming documentation, and final Capstone Sign-Off. |

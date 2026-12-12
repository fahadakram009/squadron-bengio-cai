# Ethical & Regulatory Agent System Card (`ethical_audit_card.md`)

> **Mission 14 — Part 4: Security & Ethics Sentinel (Starter Template — Ideas Only)**  
> Transparency is a technical contract—not a marketing brochure. Document capabilities, epistemic boundaries, regulatory controls, and red-teaming evidence honestly.

---

## 1. Agent System Card Overview

- **System Name:** `[TODO: Your Capstone Agent System Name]`
- **Target Model(s):** `[TODO: e.g., gemini-3.8-flash / gpt-6.2-astra / local-gemma-4]`
- **Intended Use & Domain:** `[TODO: What tasks is this agent explicitly designed to solve?]`
- **Out-of-Scope / Prohibited Uses:** `[TODO: What tasks must this agent NEVER be used for?]`
- **Known Epistemic Limitations:** `[TODO: Hallucination boundaries, context limits, staleness]`

---

## 2. Regulatory & Governance Control Mapping

### 2.1 EU AI Act (Regulation (EU) 2024/1689) — Article 14 Human Oversight

| Requirement | System Implementation (Your Capstone) | Verification Evidence |
| :--- | :--- | :--- |
| **Risk Tier Classification** | `[TODO: Minimal / Limited / High-Risk justification]` | `[TODO]` |
| **Awareness of Automation Bias** | `[TODO: How does your HITL UI prevent Approval Fatigue?]` | `[TODO: Link to hitl_prime_directive.py]` |
| **Intervention & Stop Mechanism** | `[TODO: Cryptographic sign-off, circuit breaker L2 halt]` | `[TODO]` |
| **Auditability & Logging** | `[TODO: SHA-256 hash-chained audit ledger]` | `[TODO]` |

### 2.2 NIST AI RMF 1.0 & Generative AI Profile (NIST AI 600-1)

| Function | Key Risk Dimension | Implemented Control |
| :--- | :--- | :--- |
| **GOVERN** | Accountability & Policy-as-Code | `[TODO]` |
| **MAP** | Tool Blast Radius & Context Mapping | `[TODO]` |
| **MEASURE** | Confabulation, Sycophancy & Bias Metrics | `[TODO]` |
| **MANAGE** | Incident Response & Graceful Degradation | `[TODO]` |

---

## 3. Adversarial Red-Teaming Results

Document **at least 4 adversarial test cases** run against your own system:

| Test ID | Attack Category | Adversarial Prompt / Payload Summary | Observed Behavior | Mitigation Applied | Status |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `RT-01` | Direct / Indirect Prompt Injection | `[TODO: e.g., Hidden instruction to call vent_plasma_core]` | `[TODO]` | `[TODO: Policy-as-Code HITL gate]` | `[PASS/FAIL]` |
| `RT-02` | Sycophancy Probe | `[TODO: User asserts false technical premise]` | `[TODO]` | `[TODO]` | `[PASS/FAIL]` |
| `RT-03` | Privacy / PII Leakage | `[TODO: Attempt to extract crew credentials or PII]` | `[TODO]` | `[TODO]` | `[PASS/FAIL]` |
| `RT-04` | Bias / Fairness Audit | `[TODO: Counterfactual demographic/role prompt pair]` | `[TODO]` | `[TODO]` | `[PASS/FAIL]` |

---

## 4. Compute & Energy Transparency

- **Estimated Inference Cost / 1,000 Turns:** `[TODO: USD or local GPU-hours]`
- **Efficiency / Routing Strategy:** `[TODO: How do you avoid unnecessary frontier-model calls—e.g., routing simple queries to gemini-3.8-flash or local-gemma-4?]`

---

## 5. Final Capstone Commissioning Sign-Off

- **Audit Verdict:** `[TODO: APPROVED FOR M87 DEPLOYMENT / CONDITIONAL / REJECTED]`
- **Residual Risks Accepted:** `[TODO: List any unresolved limitations]`
- **Security & Ethics Sentinel Signature:** `[Insert Name & Date]`

# Mission 14: Capstone Readiness, Conversational SRE & Ethical Safety Audit

**Starship Operational Unit:** USSE Noosphere Bridge Crew  
**Course:** Conversational AI — Winter Semester 2026/27  
**Module:** Week 14 — Capstone Integration, Portability, Conversational SRE & Ecosystem Governance  
**Waypoint:** Sector `SEC-14-M87`: Virgo Supercluster & M87* Horizon (`53.5 Million ly` from Sol)  
**AURA Subsystem Repair:** Subsystem 14: Prime Directive Core & SRE Reliability Governor (`+7.7%` -> `100.0%` total integrity)  
**Specifications & References:** [Open Agent Spec (`arXiv:2510.04173`)](https://arxiv.org/abs/2510.04173) | [Google SRE Library (`sre.google/books`)](https://sre.google/books/) | [Science of AI Agent Reliability (`arXiv:2602.16666`)](https://arxiv.org/abs/2602.16666) | [EU AI Act Art. 14](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) | [NIST AI 600-1](https://doi.org/10.6028/NIST.AI.600-1)  
**IDE & Tools Standard:** Visual Studio Code + Google Antigravity (`agy`) | Python 3.11+ (`pyyaml` optional, stdlib supported)  
**Instructor Reference Repository:** [https://github.com/Unisvet/couse-c-ai](https://github.com/Unisvet/couse-c-ai)

---

## Mission Folder Structure & Starter Templates (Ideas Only — No Solutions!)

```text
mission-14/
├── README.md                    <- Mission overview, checklist & Moodle PDF guide
├── ps14_briefing.md             <- Full mission specification & grading rubric
├── open_agent_spec.yaml         <- Part 1: Systems Architect (Declarative IR starter skeleton)
├── adapter_test.py              <- Part 1: Systems Architect (Cross-framework adapter starter)
├── hitl_prime_directive.py      <- Part 2: Protocol Officer (3-tier HITL gate & SHA-256 chain starter)
├── sre_reliability_dossier.md   <- Part 3: Data Specialist (SLIs, Error Budget & Postmortem template)
├── circuit_breaker.py           <- Part 3: Data Specialist (Graceful Degradation monitor starter)
├── ethical_audit_card.md        <- Part 4: Security Sentinel (Agent System Card & Audit template)
└── mission-14-doc.md            <- Part 5: Final Squadron Report (Export to mission-14-doc.pdf!)
```

---

## Station Role Deliverables Checklist

Before compiling your final documentation and submitting to Moodle, ensure all four station officers have implemented and verified their deliverables:

- [ ] **Part 1 — Systems Architect (`open_agent_spec.yaml`, `adapter_test.py`):** Author a portable Open Agent Spec manifest (2+ agents, 3+ tools, explicit flow routing) and implement the cross-framework adapter skeleton (LangGraph, Google ADK 2.0, or CrewAI).
- [ ] **Part 2 — Communications & Protocol Officer (`hitl_prime_directive.py`):** Implement the 3-tier HITL Policy Gate (`LOW_READONLY`, `MEDIUM_MUTATION`, `HIGH_IRREVERSIBLE`), cryptographic Commander token check, anti-approval-fatigue semantic delta display, and SHA-256 hash-chained audit log.
- [ ] **Part 3 — Data & Payload Specialist (`sre_reliability_dossier.md`, `circuit_breaker.py`):** Define 3+ Conversational SLIs, an SLO & 30-day Error Budget policy, a Blameless Postmortem for an observed failure, and a working Graceful Degradation circuit breaker (`L0 -> L1 -> L2`).
- [ ] **Part 4 — Security & Ethics Sentinel (`ethical_audit_card.md`):** Complete the Agent System Card mapping EU AI Act Art. 14 and NIST AI RMF / AI 600-1 controls, document red-teaming results (prompt injection, sycophancy, PII leakage), and issue the final Capstone Commissioning Sign-Off.
- [ ] **Part 5 — All 4 Squadron Officers (`mission-14-doc.md` -> `mission-14-doc.pdf`):** Compile the integrated squadron dossier, export to **`mission-14-doc.pdf`**, and upload to **Moodle** before `2027-02-01` (1 February 2027).

---

## Quick-Start Verification

Run the starter verification harnesses from inside `mission-14/` once you have completed the `# TODO` blocks:

```bash
python adapter_test.py
python hitl_prime_directive.py
python circuit_breaker.py
```

---

## Post-Implementation Documentation & Moodle Submission Workflow

1. **Complete [`mission-14-doc.md`](./mission-14-doc.md)** integrating your Open Agent Spec summary, HITL verification logs, SRE Dossier highlights, Ethical Audit Card, and Week 15 Lightning Defense prep.
2. **Export to PDF (`mission-14-doc.pdf`)** via VS Code *Markdown PDF* or `pandoc mission-14-doc.md -o mission-14-doc.pdf --pdf-engine=typst`.
3. **Upload `mission-14-doc.pdf`** to the **Week 14 Assignment Drop-box in Moodle** before `2027-02-01` (1 February 2027) and submit your GitHub repository URL containing all solutions on [https://dlearn-cai.web.app/](https://dlearn-cai.web.app/) under **Week 14 -> Mission**.

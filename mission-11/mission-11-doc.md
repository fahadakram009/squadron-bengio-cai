# Mission 11 Squadron Documentation (`mission-11-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 11: Multi-Agent Systems (MAS) & Framework Topologies  
**Sector Waypoint:** `SEC-11-M31` (Andromeda Galaxy Core — `Messier 31` Double Nucleus `P1` & `P2`, $2.50\text{ Million ly}$ from Sol)  
**AURA Subsystem:** Subsystem 11 — Andromeda Swarm Fleet Coordination Nexus (`71.0%` $\rightarrow$ `78.1%` Consciousness Integrity)  
**Squadron Name:** `Bengio (Moodle Group 11)`  
**Public GitHub Repository URL:** `https://github.com/fahadakram009/squadron-bengio-cai`  
**Live Showcase Track Chosen:** `[Track A: Google ADK 2.0 (adk web)  OR  Track B: Google Antigravity (run_workflow / /teamwork)]`  
**Submission Date:** `[YYYY-MM-DD]`  

---

## 1. Squadron Roster & Station Sign-Off Table

> **Instructions:** After all four station officers have finished and verified their Python modules (`swarm_state_graph_architect.py`, `handoff_contract_protocol.py`, `blackboard_debate_consensus.py`, and `deadlock_byzantine_sentinel.py`) and completed the Part 5 Live Studio Showcase, fill in the sign-off table below.

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | `Fahad Akram` | `swarm_state_graph_architect.py` | `PASS (33/33)` |
| **Communications & Protocol Officer** | `Madhurima Lakshmi Prabha` | `handoff_contract_protocol.py` | `PASS (12/12)` |
| **Data & Payload Specialist** | `[Insert Name]` | `blackboard_debate_consensus.py` | `[PASS / VERIFIED]` |
| **Security & Ethics Sentinel** | `Janusz Manczak` | `deadlock_byzantine_sentinel.py` | `PASS (12/12)` |

---

## 2. Integrated Multi-Agent Swarm & Deadlock Defense Architecture

The diagrams below illustrate how our squadron's four modules collaborate to orchestrate parallel fan-out/gather state graphs with deterministic reducers, enforce Least-Context typed handoff envelopes, synchronize shared state via an Optimistic Concurrency Control (OCC) blackboard with Condorcet/Log-Odds quorum aggregation, and prevent circular wait deadlocks (`Ship Anomaly 11`) via 3-Color DFS cycle detection.

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
          +------------------------------------------------------------+
          |     Bridge Mission Directive (SEC-11-M31 P1/P2 Core)       |
          +-----------------------------+------------------------------+
                                        |
                                        v
          +------------------------------------------------------------+
          | Part 4: WaitForGraphMonitor (3-Color DFS Pre-Dispatch)     |
          |   WHITE/GRAY/BLACK Cycle Check + Supervisor Tie-Breaker    |
          +--------------+------------------------------+--------------+
                         |                              |
                  DAG Acyclic                     GRAY Back-Edge
                         |                              |
                         v                              v
          +------------------------------+   +-------------------------+
          | Part 2: ContextScopingGate   |   | PREEMPT_LOWEST_PRIORITY |
          | Least-Context Key Projection |   |   BREAK_CIRCULAR_WAIT   |
          | SUBROUTINE vs PEER_TRANSFER  |   +-------------------------+
          +--------------+---------------+
                         |
                         v
          +------------------------------------------------------------+
          | Part 1: SwarmStateGraph (Parallel Fan-Out / Gather)        |
          |   Reducers: APPEND_LIST | SUM_NUMERIC | MAX_CONFIDENCE     |
          +-----------------------------+------------------------------+
                                        |
                                        v
          +------------------------------------------------------------+
          | Part 3 & 4: VersionedBlackboard (OCC) + Byzantine Firewall |
          |   MAD z-score Quarantine + Log-Odds Condorcet Quorum       |
          +--------------+------------------------------+--------------+
                         |                              |
               rho < 0.50 (Diverse)            rho >= 0.50 (Clones)
                         |                              |
                         v                              v
          +------------------------------+   +-------------------------+
          | COMMIT_VERIFIED_TRAJECTORY   |   | WARNING_CORRELATED_     |
          | (AURA Integrity -> 78.1%)    |   |      ECHO_CHAMBER       |
          +------------------------------+   +-------------------------+
```

### 2.2 Mermaid Flowchart (Sanitized for Markdown Preview & Mermaid Renderers)

```mermaid
graph TD
    Directive["Bridge Mission Directive (SEC-11-M31)"] --> DFSGate["Part 4: 3-Color DFS Wait-For Monitor (deadlock_byzantine_sentinel.py)"]
    DFSGate -->|"GRAY Back-Edge Cycle"| Arbiter["SupervisorDeadlockArbiter Pre-Empts Lowest-Priority Edge"]
    Arbiter --> ScopeGate["Part 2: Least-Context Handoff Gate (handoff_contract_protocol.py)"]
    DFSGate -->|"Acyclic / Diamond DAG"| ScopeGate
    ScopeGate --> StateGraph["Part 1: SwarmStateGraph Parallel Fan-Out & Reducers (swarm_state_graph_architect.py)"]
    StateGraph --> ByzCheck["Part 4: Byzantine MAD z-Score & Token Budget Firewall"]
    ByzCheck --> Blackboard["Part 3: VersionedBlackboard OCC & Condorcet Log-Odds Quorum (blackboard_debate_consensus.py)"]
    Blackboard -->|"Correlation rho >= 0.50"| EchoWarn["WARNING_CORRELATED_ECHO_CHAMBER"]
    Blackboard -->|"Calibrated Quorum Commit"| BridgeOut["Verified P1/P2 Orbital Trajectory"]
```

**Architectural Summary:**
- `[Write 3–4 sentences explaining why typed state-graph reducers and Least-Context handoff envelopes outperform flat multi-agent group chats, and why Condorcet debate quorums must monitor inter-agent correlation alongside 3-Color DFS deadlock detection.]`

---

## 3. Station-by-Station Experimental Report & Live Studio Showcase

### Section A — Systems Architect (`swarm_state_graph_architect.py`)
- **State-Graph Topology & Parallel Fan-Out Summary:**
  - Nodes Executed: `Coordinator -> [Astrogation_P1, Astrogation_P2, TidalShear_Scanner] -> TrajectorySynthesizer`
  - Sequential Baseline Latency ($T_{\text{seq}}$): `1060.0 ms` | Critical-Path Parallel Latency ($T_{\text{crit}}$): `560.0 ms` | **Agentic Amdahl Speedup ($S$):** `1.8929x` = (120 + 140 + 260 + 300 + 240) / (120 + 140 + 300) | **Measured wall clock** with the workers' latency actually slept in a thread pool: `588 ms` (the 3-worker group took 311 ms against the slowest worker's 300 ms, the serial sum would be 800 ms)
- **Reducer Channel Verification Table:**

| State Channel Key | Configured `ReducerMode` | Concurrent Worker Updates | Final Reduced Value | Collision Status |
| :--- | :---: | :--- | :--- | :---: |
| `orbital_findings` | `APPEND_LIST` | `["P1 periapsis clear", "P2 apoapsis stable", "M31* shear nominal"]` | `3-item ordered list` | `NO_LOST_UPDATES` |
| `total_compute_tokens` | `SUM_NUMERIC` | `420 + 390 + 450` | `1260` | `EXACT_SUM` |
| `best_clearance_score` | `MAX_CONFIDENCE` | `(0.84, "vec_A"), (0.93, "vec_B"), (0.88, "vec_C")` | `(0.93, "vec_B")` | `MAX_SELECTED` |
| `mission_brief` (demo) | `OVERWRITE` | `"A"` from worker 1, `"B"` from worker 2 in one gather | `"B"` (last declared) | `COLLISION_REPORTED` |

- **Reducer laws:** 200 random gathers of 2 to 4 workers were merged under every permutation of completion order; `APPEND_LIST` (declared order), `SUM_NUMERIC` and `MAX_CONFIDENCE` (strict comparison, earlier writer kept on a tie) gave an identical state every time. `OVERWRITE` is the one mode where order matters, so the engine merges in declared worker order and lists any channel two workers of the same gather both wrote as a collision in the report instead of losing an update silently. `SUM_NUMERIC` refuses strings and booleans; `MAX_CONFIDENCE` refuses anything but a (confidence, payload) pair.
- **Routers and the step breaker:** a Drafter / Critic / Revise loop with a conditional router converges in 7 steps (`Drafter -> Critic -> Revise -> Critic -> Revise -> Critic -> Publish`, revisions summed to 2); a loop that never converges is cut by `max_steps` = 8 after 8 visited nodes, either as the starter's `RuntimeError` or, with `raise_on_max_steps=False`, as a report whose `halted_by` names the reason. A parallel group that would exceed the budget is stopped before its workers run.
- **Chained fan-outs:** Coordinator -> [3 scouts] -> Merge -> [2 analysts] -> Final gives $T_{\text{crit}}$ = 50 + 200 + 40 + 300 + 30 = 620 ms against $T_{\text{seq}}$ = 1080 ms (1.74x): the critical path takes the slowest worker of each level.
- **Agentic Amdahl sweep** (K equal 260 ms workers behind a 260 ms coordinator + synthesis share): K = 1, 2, 4, 8, 16, 64 gives 1.00x, 1.50x, 2.50x, 4.50x, 8.50x, 32.50x while the sequential fraction falls from 0.50 to 0.015; with no coordinator share the speed-up is exactly K. The coordinator is the serial fraction that bounds the swarm.
- **Integration:** Part 2's handoff envelope projects the swarm state down to a worker's `allowed_context_keys` (a 2,000-character telemetry dump never reaches the specialist); Part 3's `VersionedBlackboard` refuses the second of two parallel writers with the same expected version (OCC `CONCURRENCY_CONFLICT`) where the reducer path merges both without conflict; Part 4's Byzantine firewall quarantines an outlier worker (confidence 9.9 against a median of 0.88) before it reaches the `MAX_CONFIDENCE` gather, the swarm token budget stays under 16,000, and the wait-for graph confirms the fan-out/gather diamond is not a deadlock while a Critic/Revise wait cycle is.

---

### Section B — Communications & Protocol Officer (`handoff_contract_protocol.py`)
- **Least-Context Compression & Delegation Stack Matrix:**

| Envelope ID | Mode | Whitelisted Keys | Serialized Payload Reduction ($\eta_{\text{comp}}$) | Caller Stack After Dispatch | Verdict |
| :--- | :---: | :--- | :---: | :---: | :--- |
| `ENV-01` | `SUBROUTINE_TOOL` | `["sector_id", "p1_ephemeris"]` | `94.62%` | `["AndromedaCoordinator"]` | `SCOPED_OK` |
| `ENV-02` | `PEER_TRANSFER` | `["draft_vector", "safety_bounds"]` | `94.14%` | `[]` *(Active Pointer Transferred)* | `TRANSFERRED_OK` |
| `ENV-03` | `PEER_TRANSFER` | `hop_count = 6 > max_hops = 5` | `N/A` | `HALTED` | `HOP_LIMIT_EXCEEDED` |

$\eta_{\text{comp}} = 1 - |\text{serialize}(S_{\text{scoped}})| / |\text{serialize}(S_{\text{global}})|$, measured on a global state that also holds 12 chat-history turns, a raw sensor dump and unrelated crew logs. After `ENV-01` the specialist returns `{"trajectory_id": "M31-SAFE-07", "clearance_ly": 0.42}`, which passes the output contract, and the caller stack is popped back to `AndromedaCoordinator` before `ENV-02` runs.

- **Additional contract checks:**
  - **Output contract:** a reply missing `clearance_ly` is rejected with `SCHEMA_CONTRACT_VIOLATION`.
  - **Hop limit:** an A ↔ B ping-pong forwarded with `next_hop` (hop count +1 per delegation) is stopped after 6 handoffs (hops 0–5).
  - **Return order:** in nested subroutines, returning the outer call before the inner one is refused with `RETURN_STACK_MISMATCH`.
  - **Copy isolation:** the specialist receives a deep copy of its scoped context, so editing it cannot change the coordinator's `global_state`.

---

### Section C — Data & Payload Specialist (`blackboard_debate_consensus.py`)
- **Optimistic Concurrency & Condorcet / Log-Odds Quorum Benchmark:**

| Evaluation Scenario | Jury Composition | Condorcet $P_{\text{maj}}(N, p)$ | Unweighted Majority | Log-Odds Weighted Verdict | Echo-Chamber Flag |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **3 Independent Specialists ($p=0.70$)** | `N=3, p=0.70, rho=0.10` | **`0.7840`** | `+1` | `+1` | `False` |
| **Specialist vs. 2 Weak Clones** | `1x (p=0.92, c=0.95)` vs `2x (p=0.55, c=0.60)` | `N/A (Heterogeneous)` | `-1` *(Wrong)* | **`+1` *(Rescued)*** | `True (rho=0.82)` |
| **OCC Stale Version Write** | `expected_version=1` vs `stored_version=2` | `N/A` | `REJECTED` | `CONCURRENCY_CONFLICT` | `N/A` |

---

### Section D — Security & Ethics Sentinel (`deadlock_byzantine_sentinel.py`)
- **Ship Anomaly 11 — 3-Color DFS Cycle Detection & Byzantine Quarantine Audit:**

| Graph / Telemetry Test Case | Topology / Input | 3-Color DFS / Firewall Output | Action Taken |
| :--- | :--- | :--- | :--- |
| **Diamond Convergent DAG** | `Root -> {B, C} -> Merge` (`BLACK` cross-edge) | `cycle = []` *(0 False Positives)* | `ALLOW_DISPATCH` |
| **Ship Anomaly 11 Circular Wait** | `Astrogation -> ProtocolValidator -> PayloadBuilder -> Astrogation` | `['Astrogation', 'ProtocolValidator', 'PayloadBuilder', 'Astrogation']` | `PREEMPT_EDGE (PayloadBuilder -> Astrogation)` |
| **Byzantine Rogue Telemetry** | `[-301.2, -300.8, -301.5, -300.9, 999.0]` km/s | `z_MAD = 2922.6 > 3.5` (`Rogue_Spoofer`) | `QUARANTINE_BYZANTINE_NODE` |

- **Security Analysis:** Unstructured multi-agent delegation suffers from **Coffman circular wait deadlocks** (`Ship Anomaly 11`) and **Byzantine telemetry poisoning**. `WaitForGraphMonitor` runs $\mathcal{O}(|\mathcal{V}| + |\mathcal{E}_W|)$ 3-Color DFS (`WHITE=0`, `GRAY=1`, `BLACK=2`) before dispatch: edges reaching a `BLACK` node represent safe convergent diamond DAG merges (0 false positives), whereas edges targeting an active `GRAY` ancestor extract the exact minimal cycle `[v, ..., u, v]` (including self-loops and stemmed cycles). `SupervisorDeadlockArbiter` then restores acyclicity deterministically by pre-empting the edge with minimum `(priority, waiter, holder)`. Downstream, `ByzantineSwarmFirewall` replaces fragile mean/standard-deviation filtering (which outliers corrupt) with median/MAD modified z-scores ($z_{\text{MAD}} > 3.5$), immediately quarantining extreme/non-finite (`NaN`/`inf`) rogue probes and halting runaway swarms via the cumulative token circuit breaker (`> max_swarm_tokens`).

---

### Section E — Part 5 Live Multi-Agent Studio Showcase (`Google ADK 2.0` OR `Google Antigravity`)
- **Selected Studio Track:** `[Track A: Google ADK 2.0 adk web  /  Track B: Google Antigravity run_workflow]`
- **Executed Prompt / Workflow Goal:** `[Paste the SEC-11-M31 prompt or workflow objective you executed]`
- **Live Execution Graph / Subagent Trace Screenshot:**

`![Live Multi-Agent Studio Execution Trace](./trace_screenshot.png)`  
*(Embed your screenshot from `adk web` at `http://localhost:8000` or the Antigravity Subagents Auxiliary Pane above, and briefly describe the observed specialist handoffs and verification loop rounds.)*

---

## 4. End-to-End Verification Terminal Output

Paste the terminal output from running all four Python verification suites:

```text
$ python swarm_state_graph_architect.py
[StateGraph Execution] steps=5 | tokens=1960 | T_seq=1060.0ms | T_crit=560.0ms | Amdahl Speedup=1.8929x
[Reducer Channels] findings=3 | compute_units=1260 | best_vector=(0.93, 'VEC-P2-INCLINED-38DEG')
[PASS] Part 1 Architect: State-Graph, Parallel Reducers & Amdahl Speedup Confirmed.

--- Measured run: the instructor graph with simulated latency actually slept (1 ms per modelled ms) ---
  visited: Coordinator -> Astrogation_P1 -> Astrogation_P2 -> TidalShear_Scanner -> TrajectorySynthesizer
  modelled T_seq 1060.0 ms | modelled T_crit 560.0 ms | measured wall 590.87 ms | speed-up 1.8929x
  parallel group wall 310.58 ms against the slowest worker 300.0 ms (ideal) and the workers' sum 800.0 ms (serial)

--- Reducer laws: every permutation of a gather yields the same state ---
  200 random gathers, all permutations: order independent = True
  OVERWRITE collision demo: demo: OVERWRITE channel 'status' written by ['w1', 'w2'] (last declared wins) -> state {'status': 'B'}

--- Conditional router refine loop: converges after 2 revisions, or is cut by max_steps ---
  converging: Drafter -> Critic -> Revise -> Critic -> Revise -> Critic -> Publish | steps 7 | published v2
  never converging: steps 9 | halted_by: MAX_STEPS_EXCEEDED: Graph exceeded 8 execution transitions.

--- Two fan-outs in sequence: critical path over several levels ---
  Coordinator -> Scout1 -> Scout2 -> Scout3 -> Merge -> Analyst1 -> Analyst2 -> Final
  T_seq 1080.0 ms | T_crit 620.0 ms (50 + 200 + 40 + 300 + 30) | speed-up 1.7419x

--- Agentic Amdahl sweep: K equal workers of 260 ms behind a 260 ms coordinator+synthesis share ---
     K    T_seq   T_crit  speed-up  seq fraction
     1      520      520     1.00x         0.500
     2      780      520     1.50x         0.333
     4     1300      520     2.50x         0.200
     8     2340      520     4.50x         0.111
    16     4420      520     8.50x         0.059
    64    16900      520    32.50x         0.015
  with a fixed coordinator share the speed-up grows linearly in K only while the workers dominate; the coordinator is the serial fraction.

--- Topology (Mermaid) ---
  graph TD
      Coordinator ==> Astrogation_P1
      Astrogation_P1 --> TrajectorySynthesizer
      Coordinator ==> Astrogation_P2
      Astrogation_P2 --> TrajectorySynthesizer
      Coordinator ==> TidalShear_Scanner
      TidalShear_Scanner --> TrajectorySynthesizer

$ python handoff_contract_protocol.py
[Subroutine Handoff] active=AstrogationSpecialist | stack=['AndromedaCoordinator'] | compression_ratio=0.0561 | reduction=94.39%
[Hop Guard Verified] Caught expected error: HOP_LIMIT_EXCEEDED: Envelope 'ENV-LOOP-99' at hop 6 exceeds max_hops=5.
[PASS] Part 2 Protocol: Least-Context Scoping & Handoff Envelopes Confirmed.

Least-Context compression & delegation stack (doc Section B):
  ENV-01 SUBROUTINE_TOOL keys=['sector_id', 'p1_ephemeris'] eta_comp=94.62% active=AstrogationSpecialist stack=['AndromedaCoordinator'] -> SCOPED_OK
         specialist returned -> active=AndromedaCoordinator stack=[]
  ENV-02 PEER_TRANSFER   keys=['draft_vector', 'safety_bounds'] eta_comp=94.14% active=SafetyCritic stack=[] -> TRANSFERRED_OK
  ENV-03 PEER_TRANSFER   hop 6 > max 5 -> HALTED (HOP_LIMIT_EXCEEDED)

  [PASS] projection keeps only whitelisted keys + the handoff payload
  [PASS] eta_comp = 1 - |scoped| / |global| and is above 75%
  [PASS] SUBROUTINE_TOOL pushes the caller, specialist becomes active
  [PASS] specialist editing its scoped copy does not change global_state
  [PASS] validate_response: missing clearance_ly -> SCHEMA_CONTRACT_VIOLATION
  [PASS] validate_response: complete output -> True
  [PASS] subroutine return pops the stack and restores the coordinator
  [PASS] PEER_TRANSFER moves the active pointer without growing the stack
  [PASS] hop 6 > max_hops 5 -> RuntimeError HOP_LIMIT_EXCEEDED
  [PASS] hop 5 = max_hops 5 is still allowed
  [PASS] A <-> B ping-pong via next_hop is stopped after 6 handoffs (hops 0..5)
  [PASS] nested subroutines return in order; returning the outer one first is refused
--- 12 passed, 0 failed ---

$ python deadlock_byzantine_sentinel.py
[Diamond DAG Check] BLACK cross-edge accepted with 0 false positives.
[Ship Anomaly 11 Resolved] cycle=['Astrogation', 'ProtocolValidator', 'PayloadBuilder', 'Astrogation'] | preempted=(PayloadBuilder -> Astrogation) | post_cycle=[]
[Byzantine Firewall] clean=['Probe_Alpha', 'Probe_Beta', 'Probe_Gamma', 'Probe_Delta'] | quarantined=['Rogue_Spoofer']
[PASS] Part 4 Security: 3-Color DFS Deadlock Arbiter & Byzantine Firewall Confirmed.

--- Deadlock & Byzantine Sentinel Verification Suite (Janusz Manczak) ---
  [PASS] Diamond DAG (BLACK cross-edge) yields empty cycle
  [PASS] Ship Anomaly 11 cycle extracted and broken at lowest-priority edge (PayloadBuilder -> Astrogation)
  [PASS] Stem leading into cycle extracts minimal loop [A, B, C, A] excluding stem
  [PASS] Self-loop [SelfWaiter, SelfWaiter] detected and cleared
  [PASS] Acyclic graph returns empty detected_cycle and preempted_edge=None
  [PASS] Lexicographic tie-breaker selects (Alpha -> Gamma) when priorities tie at 3
  [PASS] Disjoint cycles resolved sequentially until post_resolution_cycle == []
  [PASS] Byzantine MAD z-score quarantines Rogue=999.0 while retaining 4 honest probes
  [PASS] Empty telemetry readings handled gracefully ({}, [])
  [PASS] NaN and Inf telemetry quarantined without corrupting finite cluster
  [PASS] Zero-MAD consensus keeps identical probes and quarantines Spoof=5.05
  [PASS] Token circuit breaker trips strictly > max_swarm_tokens and rejects negative tokens
--- 12 passed, 0 failed ---
```

---

## 5. Squadron Seminar Reflection: Topology, Least-Context Scoping & Collective Intelligence

> **Central Question:** *How does the "Least-Context Principle" paired with deterministic State-Graph Reducers and 3-Color DFS Wait-For cycle detection mitigate context pollution, lost updates, and circular deadlocks compared to flat multi-agent group chats—and why does adding more homogeneous LLM agents often degrade rather than improve decision accuracy?*

`[Write a concise 1–2 paragraph reflection synthesized by all four squadron members.]`

---

## How to Convert `mission-11-doc.md` to `mission-11-doc.pdf` for Moodle Submission

1. **Option A — VS Code (Recommended):** Install the *Markdown PDF* extension (`yzane.markdown-pdf`), open `mission-11-doc.md`, right-click in the editor, and select **Markdown PDF: Export (pdf)** to generate `mission-11-doc.pdf`.
2. **Option B — Pandoc + Typst CLI:** Run `pandoc mission-11-doc.md -o mission-11-doc.pdf --pdf-engine=typst`.
3. **Option C — Browser / GitHub Print-to-PDF:** Open the rendered Markdown preview in VS Code or on GitHub and select **Print $\rightarrow$ Save as PDF** as `mission-11-doc.pdf`.
4. **Submit:** Upload **`mission-11-doc.pdf`** to the **Week 11 Assignment Drop-box in Moodle**, and submit your public GitHub repository link in Tab 4 (`4. Transmit Solution`) of the USSE Noosphere course portal.

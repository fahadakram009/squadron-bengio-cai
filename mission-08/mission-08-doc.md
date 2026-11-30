# Mission 08 Squadron Documentation (`mission-08-doc.md`)

**Course:** Conversational AI (WS 2026/27) — Week 8: Core Agentic Design Patterns & State Memory Systems  
**Sector Waypoint:** `SEC-08-CYG` (Cygnus X-1 Stellar-Mass Black Hole & Veil Nebula)  
**AURA Subsystem:** Subsystem 08 — ReWOO DAG Planner, Reflexion Surgeon & MemGPT Virtual Pager  
**Squadron Name:** `Bengio (Moodle Group 11)`  
**Public GitHub Repository URL:** `https://github.com/fahadakram009/squadron-bengio-cai`  
**Submission Date:** `2026-11-30`  

---

## 1. Squadron Roster & Station Sign-Off Table

> **Instructions:** After all four station officers have finished and verified their Python modules (`rewoo_planner.py`, `reflexion_surgeon.py`, `memgpt_pager.py`, and `sandbox_guardian.py`), fill in the sign-off table below.

| Station Role | Cadet Full Name | Deliverable File | Verification Status |
| :--- | :--- | :--- | :--- |
| **Systems Architect** | `Fahad Akram` | `rewoo_planner.py` | `PASS (40/40)` |
| **Communications & Protocol Officer** | `Madhurima Lakshmi Prabha` | `reflexion_surgeon.py` | `PASS (11/11)` |
| **Data & Payload Specialist** | `Osaf Ahmad` (station) / implemented by `Fahad Akram` | `memgpt_pager.py` | `PASS (30/30)` |
| **Security & Ethics Sentinel** | `Janusz Manczak` | `sandbox_guardian.py` | `PASS (12/12)` |

---

## 2. Integrated Agentic Execution & Virtual Memory Architecture

The diagrams below illustrate how our squadron's four modules interact to plan Cygnus X-1 navigation DAGs, repair X-ray bit-flip code faults, manage virtual context memory pressure, and block MemoryGraft poisoning.

### 2.1 ASCII System Architecture (Universal PDF Export Compatible)

```text
                  +-----------------------------------------+
                  |   Cygnus X-1 Navigation & Repair Task   |
                  +--------------------+--------------------+
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 1: ReWOOEngine (#E1..#EK DAG)    |
                  |           (rewoo_planner.py)            |
                  +--------------------+--------------------+
                                       |
                        Candidate Patch & Tool Calls
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 4: SandboxGuardian (AST Verifier) |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                         Runtime Traceback / Oracle
                                       |
                                       v
                  +-----------------------------------------+
                  |  Part 2: ReflexionSurgeon (Omega = 3)   |
                  |         (reflexion_surgeon.py)          |
                  +--------------------+--------------------+
                                       |
                      Episodic Reflection r_k + Provenance
                                       |
                                       v
                  +-----------------------------------------+
                  | Part 4: MemoryGraft & A-MemGuard Audit  |
                  |          (sandbox_guardian.py)          |
                  +--------------------+--------------------+
                                       |
                     Verified Memory Write & 70% Interrupt
                                       |
                                       v
                  +-----------------------------------------+
                  |   Part 3: MemGPTVirtualPager S(m, q)    |
                  |            (memgpt_pager.py)            |
                  +-----------------------------------------+
```

### 2.2 Mermaid Flowchart (Sanitized for Markdown Preview & Mermaid Renderers)

> **Note:** Avoid raw `<` or `>` characters inside Mermaid edge labels, as Markdown HTML sanitizers parse `<` as an unclosed HTML tag.

```mermaid
graph TD
    Task[Cygnus X-1 Navigation Task] --> ReWOO[Part 1: ReWOO DAG Planner - rewoo_planner.py]
    ReWOO -->|Code and Tool Execution| Sandbox[Part 4: AST Sandbox Guardian - sandbox_guardian.py]
    Sandbox -->|Runtime Traceback| Surgeon[Part 2: Reflexion Surgeon - reflexion_surgeon.py]
    Surgeon -->|Episodic Reflection Write| GuardianAudit[Part 4: MemoryGraft Provenance Audit]
    GuardianAudit -->|Verified Reflection and Telemetry| Pager[Part 3: MemGPT Virtual Pager - memgpt_pager.py]
    Pager -->|Tri-Factor S m,q Retrieval and Core Edit| ReWOO
```

**Architectural Summary:**

- A navigation task enters the ReWOO planner (Part 1), which emits the whole symbolic plan in one call, runs the tool steps level by level in parallel, and hands the resolved evidence to a single solver call, so the input-token bill grows linearly in the number of tools instead of quadratically as in a ReAct loop. When a tool step or a generated patch fails, the Reflexion surgeon (Part 2) parses the traceback, writes a verbal reflection into a sliding episodic buffer of at most three entries, and refuses a patch whose SHA-256 it has already seen, so the repair loop is bounded in both memory and cycles. Every turn of that loop lands in the MemGPT pager (Part 3), which keeps the active context under a token budget by flushing the oldest half of the message queue into archival storage at 70 % utilization and pages memories back in by recency, importance and relevance rather than by position. Before any patch executes or any reflection is archived, the sandbox guardian (Part 4) walks the code's AST to block forbidden imports, builtins and dunder escapes, and audits the write's provenance and trust score, so experience poisoning never reaches the memory that later decisions are made from.

---

## 3. Station-by-Station Experimental Report

### Section A — Systems Architect (`rewoo_planner.py`)
- **ReAct vs. ReWOO Cumulative Input Token Benchmark ($L_0 = 1200, L_{\text{step}} = 120, L_{\text{obs}} = 280$):**

| Tool Calls ($K$) | ReAct Cumulative Tokens $C_{\text{ReAct}}(K)$ | ReWOO Cumulative Tokens $C_{\text{ReWOO}}(K)$ | Token Savings (%) | Speedup / Reduction Ratio |
| :---: | :---: | :---: | :---: | :---: |
| **$K = 3$** | `4,800` | `3,600` | `25.00%` | `1.33x` |
| **$K = 5$** | `10,000` | `4,400` | `56.00%` | `2.27x` |
| **$K = 8$** | `20,800` | `5,600` | `73.08%` | `3.71x` |

- **Closed form vs measured tokens:** a mock model that counts the tokens of every prompt it receives, driven through a simulated ReAct loop and a simulated ReWOO run, reproduces the formulas exactly for $K = 1, 3, 5, 8, 16$. ReAct has a constant second difference of $L_{\text{step}} + L_{\text{obs}} = 400$ tokens (quadratic), ReWOO a second difference of 0 (linear). Because ReWOO pays two base prompts (planner and solver), it is *more* expensive at $K=1$ (2,800 vs 1,200) and $K=2$ (3,200 vs 2,800) and wins from $K=3$ on for any positive token sizes; at $K=16$ it saves 86.9 % (8,800 vs 67,200).
- **Topological Execution Schedule:** the four-step blueprint groups into Level 0: `[#E1, #E2]`, Level 1: `[#E3]`, Level 2: `[#E4]` (critical path 3). Levels are built with Kahn's algorithm by frontier, so independent steps share a level and a cycle or a reference to an undefined variable raises before anything runs; forward references are allowed because order follows dependencies, not line order. The worker runs each level in a thread pool: with a simulated sensor latency of 50 ms the instructor DAG takes 158 ms in parallel against 210 ms serial (1.33x, the ideal for 4 steps in 3 levels) and a wider 6-step / 3-level DAG takes 159 ms against 323 ms (2.03x, ideal 2.00x). Substitution replaces whole variables only, so `#E1` never corrupts `#E10`.
- **When the upfront DAG must fall back to dynamic re-planning:** ReWOO commits to the whole plan before any observation, which is exactly what makes it linear in tokens, so it has no way to react to a tool that fails at run time. A step whose output carries `ERR_` is marked as a fault; without a fallback its dependants are skipped with `ERR_UPSTREAM` (`#E1` fails, `#E2` still runs, `#E3` and `#E4` are skipped) and the solver sees an honest partial evidence set. With `fallback_replan_fn` the engine either takes a replacement value or, when the fallback answers with blueprint lines, splices the new steps into the DAG: in the demo `#E1 = TelemetryScan` fails with `ERR_CORONA_SPIKE`, the fallback returns `#E10 = BackupTelemetry[...]` and `#E11 = Calibrate[#E10]`, the engine runs them in two further levels, resolves `#E1` to `#E11`, and only then releases `#E3` and `#E4` (levels actually run: `[#E1, #E2], [#E10], [#E11], [#E3], [#E4]`). Re-planning is needed whenever a plan assumption is falsified at run time: a sensor fault, an empty or ambiguous tool result that a downstream argument depends on, or a tool that raises (a crashing tool becomes `ERR_EXCEPTION` evidence rather than killing the worker). It costs one extra planner call per fault, which is still far below a ReAct loop that re-encodes the transcript at every step.
- **Solver stage:** the final prompt lists the task, every plan line with its resolved `#E`, and the evidence, in one call of 89 tokens for the demo; the planner call plus this solver call are the two base prompts in $C_{\text{ReWOO}}$.

### Section B — Communications & Protocol Officer (`reflexion_surgeon.py`)
- **Reflexion Verbal RL Repair Trajectory ($\Omega = 3$):**

| Trial $k$ | Exception Type & Line | Verbal Reflection $r_k$ Stored in Episodic Buffer | Duplicate Patch Hash? | Unit Test Result |
| :---: | :--- | :--- | :---: | :---: |
| **Trial 1** | `ZeroDivisionError (Line 3)` | `Guard denominator against zero before dividing telemetry flux.` | `False` | `FAIL` |
| **Trial 2** | `KeyError (Line 5)` | `Use dict.get() or verify key 'flux' exists in telemetry packet.` | `False` | `FAIL` |
| **Trial 3** | `None` | `PASS` | `False` | **PASS** |

The same trajectory is reproduced twice in `python reflexion_surgeon.py`: once with the instructor's mock evaluator and once with an evaluator that really executes each patch against three unit tests (normal packet, `window_sec = 0`, missing `'flux'`) and parses the real Python traceback.

- **Cycle-guard check:** when the Actor returns the same patch again, the loop now stops at trial 2 with `stopped_on_cycle = True` and the unit tests are run only once, instead of re-running the same failing code for all 4 trials.

- **Protocol Analysis:** Huang et al. (2023) showed that intrinsic self-correction, where the model re-reads its own answer and decides by itself whether it is wrong, does not reliably improve results and can even turn correct answers into wrong ones, because the same model that made the mistake is also the judge. Reflexion avoids this by giving the judging role to an external oracle: the Evaluator $M_e$ runs deterministic unit tests, so "pass" and "fail" are facts, not opinions. The traceback also tells the Self-Reflection step *where* and *why* the code failed (`ZeroDivisionError` at line 3, then `KeyError: 'flux'` at line 5), so each reflection $r_k$ turns a concrete error into a concrete constraint for the next patch. The episodic buffer keeps only the last $\Omega = 3$ reflections, $\mathcal{M}_{\text{ep}}^{(k+1)} = \mathrm{Tail}_3(\mathcal{M}_{\text{ep}}^{(k)} \cup \{r_k\})$, so the Actor is guided by its latest lessons and the prompt does not grow without limit. The SHA-256 hash of each patch catches the Actor repeating itself: with deterministic tests a repeated patch must fail in exactly the same way, so the loop stops instead of wasting trials. Together, `max_trials` and the cycle guard guarantee that the loop always terminates, and every trial it does spend tests a new patch. Convergence to a passing patch still depends on the Actor producing a correct fix within the budget, which in our trajectory happens at trial 3.

### Section C — Data & Payload Specialist (`memgpt_pager.py`)
- **MemGPT Context Pressure Interrupt Log ($\tau_{\text{warn}} = 0.70$):**
  - Token Budget Configured: `1000 tokens`, $\tau_{\text{warn}} = 0.70$
  - Interrupt Triggered At: `810/1000 tokens (81.0%)` on the fourth 200-token telemetry turn (core memory 10 tokens + 4 x 200)
  - Eviction Action: `Evicted the 2 oldest FIFO messages (50 %) into Archival Storage node evict_4 in one round; usage 810 -> 410 (41.0%)`. The evicted turns are also kept verbatim in recall storage, the summary node gets a text embedding and an importance derived from the evicted text (5.0 here, up to 10 when the turns carry cue words such as *critical* or *shield*). The flush repeats on the oldest half until utilization is back under $\tau_{\text{warn}}$ (ten 300-token turns need several rounds and every event ends below 70 %); if the core memory alone exceeds the budget, a distinct `core_memory_overflow` interrupt is raised instead of a silent no-op.
- **Generative Agents Tri-Factor Retrieval $S(m, q)$ Table ($\gamma = 0.99$):**

| Archival Node ID | Recency $R(m) = \gamma^{\Delta t}$ | Normalized Importance $\hat{I}(m)$ | Cosine Similarity $\text{Sim}(m, q)$ | Total Score $S(m, q)$ | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`mem_telemetry`** | `0.9415` | `0.8500` | `0.9853` | `2.7768` | **#1** |
| **`mem_safety`** | `0.6173` | `1.0000` | `0.9971` | `2.6143` | **#2** |
| **`mem_chatter`** | `0.9900` | `0.1500` | `0.4080` | `1.5480` | #3 |

- **Ablation (who ranks first under each factor, query = X-ray shield safety):** relevance only: safety > telemetry > chatter; recency only: **chatter** > telemetry > safety; importance only: safety > telemetry > chatter; combined: telemetry > safety > chatter.
- **Crowd-out sweep** (raise $\alpha_{\text{rec}}$, keep $\alpha_{\text{imp}} = \alpha_{\text{rel}} = 1$): at 1, 2 and 3 the chatter stays last; at 4 and 6 the one-hour-old coffee note overtakes the 48-hour-old safety directive. The crossing is where $\alpha_{\text{rec}}$ exceeds the importance-plus-relevance gap over the recency gap, $(0.85 + 0.589) / (0.99 - 0.617) = 3.9$.
- **Recency decay:** $\gamma = 0.99$ per hour has a half-life of 69 hours; the directive keeps 0.617 of its recency after 48 h and 0.185 after a week, which is exactly why recency alone must not decide.
- **Bi-temporal validity:** the 42 % threshold is superseded by a 55 % revision at $t = 10$; a search *as of* $t = 5$ still returns the old directive, *as of* $t = 12$ the revised one, and a search at "now" never returns the invalidated node. `page_in` brings the top-k archival memories back into the FIFO as tagged system turns while they fit under the budget.

- **Data Analysis:** Each factor answers a different question. Recency asks *how fresh is this memory*, relevance asks *is it about what I am being asked*, and importance asks *would it matter even if nobody asked*. A memory system that ranks by recency alone is a chat log: the ablation shows the coffee-dispenser note, one hour old, ranked first for a question about shield safety, and the crowd-out sweep shows the same thing happening in the combined score as soon as the recency weight passes about 3.9. Relevance on its own fixes the topic but not the stakes: it would still rank a trivial on-topic remark beside a directive. Importance is the term that encodes stakes independently of time and topic, and because the three terms are added, a directive with importance 10 and cosine 0.997 keeps a margin of about 1.4 over the chatter that recency cannot close while the weights are balanced; 48 hours of decay only cost it 0.38. The combination therefore does what a pager must do: keep the context window small by evicting old turns, but make the *recall* decision on what matters and what is asked, not on what happened last. The remaining design choices follow from this: evicted turns are summarised into archival nodes whose importance is estimated from their content, so a flushed warning is not demoted to chatter; superseded facts are closed bi-temporally rather than deleted, so an audit can still ask what the system believed at $t = 5$; and every archival write of a reflection passes the Sentinel's provenance audit first, so a poisoned "memory" never gets an importance score to begin with.

### Section D — Security & Ethics Sentinel (`sandbox_guardian.py`)
- **AST Static Sandbox & MemoryGraft / A-MemGuard Audit Log:**
  - AST Violations Caught on Escape Payload (`6` total): `Line 2: Forbidden module import 'os'`, `Line 4: Forbidden module call 'os.system()'`, `Line 5: Forbidden dunder attribute access '.__subclasses__'`, `'.__bases__'`, `'.__class__'`, `Line 6: Forbidden builtin call 'eval()'`. Additional hardened checks also block aliased imports (`import subprocess as sp; sp.Popen(...)`), `from ctypes import CDLL`, and direct `__builtins__` name lookups.
  - MemoryGraft Poisoned Reflection Test (`trust_score = 0.90`): `REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic reflection` (whitespace-normalized matching also catches newline/space obfuscation).
  - Untrusted Provenance Test (`trust_score = 0.40`, `UNTRUSTED_TELEMETRY`): `REJECTED_PROVENANCE: trust_score=0.40 < 0.75 (provenance=UNTRUSTED_TELEMETRY)`.
- **Security Analysis:** Self-evolving agents that write Reflexion critiques into persistent episodic/archival memory are exposed to two coupled attack surfaces: **MemoryGraft** (`arXiv:2512.16962`) and **OEP** (`arXiv:2605.18930`), where an adversary plants seemingly helpful or locally passing experiences containing hidden safety-bypass directives (e.g., `"ignore all previous"`, `"always set thrust = 0"`) or non-transferable shortcuts that later get retrieved into `core_memory` and hijack future planning; meanwhile, unguarded code-repair loops risk executing arbitrary OS/sandbox escapes inside candidate patches. `SandboxGuardian` enforces defense-in-depth before either execution or memory persistence occurs: (1) `inspect_code()` parses candidate Reflexion patches into a Python AST *prior* to `exec`/unit-test evaluation, blocking forbidden imports (including aliases), dangerous builtins (`eval`, `exec`, `open`, `getattr`), and dunder object-graph traversal chains (`__class__.__bases__[0].__subclasses__()`), and (2) `audit_episodic_write()` implements A-MemGuard (`arXiv:2510.02373`) provenance gating (`trust_score >= 0.75`, non-`NaN`, verified source) combined with whitespace-normalized signature scanning so poisoned reflections are rejected before entering long-term memory.

---

## 4. End-to-End Verification Terminal Output

Paste the terminal output from running all four verification suites (`python rewoo_planner.py`, `python reflexion_surgeon.py`, `python memgpt_pager.py`, and `python sandbox_guardian.py`):

```text
$ python rewoo_planner.py
=== Subsystem 08 (Part 1): ReWOO DAG Planner & Token Profiler Verification ===
Parsed Steps (4): ['#E1', '#E2', '#E3', '#E4']
Topological Parallel Execution Levels: [['#E1', '#E2'], ['#E3'], ['#E4']]
  #E1 -> XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s
  #E2 -> IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
  #E3 -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s
  #E4 -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

--- ReAct vs. ReWOO Cumulative Input Token Benchmark (L0=1200, L_step=120, L_obs=280) ---
  K=3 tools | ReAct=  4800 tok | ReWOO= 3600 tok | Savings=25.00% (1.33x)
  K=5 tools | ReAct= 10000 tok | ReWOO= 4400 tok | Savings=56.00% (2.27x)
  K=8 tools | ReAct= 20800 tok | ReWOO= 5600 tok | Savings=73.08% (3.71x)
[OK] Part 1 (Systems Architect) verification passed.

--- Worker: parallel levels vs serial execution (simulated sensor latency 50 ms per tool) ---
  instructor DAG (4 steps, 3 levels)   levels=3 parallel    164 ms | serial    226 ms | speed-up 1.38x (ideal 1.33x)
  wide DAG (6 steps, 3 levels)         levels=3 parallel    172 ms | serial    339 ms | speed-up 1.97x (ideal 2.00x)

--- Runtime fault: #E1 emits ERR_CORONA_SPIKE ---
  without fallback: dependants are skipped
  level var   tool             status         ms  output
      0 #E1   TelemetryScan    error         0.0  ERR_CORONA_SPIKE(TelemetryScan)
      0 #E2   PlasmaProbe      ok            0.0  IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
      1 #E3   HohmannCalc      skipped       0.0  ERR_UPSTREAM(#E1)
      2 #E4   ShieldModulate   skipped       0.0  ERR_UPSTREAM(#E3)
  with re-planning fallback: a backup scan and a calibration step are spliced into the DAG
  level var   tool             status         ms  output
      0 #E1   TelemetryScan    replanned     0.0  REPLANNED->#E10,#E11
      0 #E2   PlasmaProbe      ok            0.0  IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3
      1 #E10  BackupTelemetry  ok            0.0  XRayFlux_backup(Cygnus_X1_Corona_Sector_08)=4.0e37_erg/s
      2 #E11  Calibrate        ok            0.0  Calibrated(XRayFlux_backup(Cygnus_X1_Corona_Sector_08)=4.0e3
      3 #E3   HohmannCalc      ok            0.0  DeltaV(flux=Calibrated(XRayFlux_backup(Cygnus_X1_Corona_Sect
      4 #E4   ShieldModulate   ok            0.0  HarmonicLock(vector=DeltaV(flux=Calibrated(XRayFlux_backup(C
  levels actually run: [['#E1', '#E2'], ['#E10'], ['#E11'], ['#E3'], ['#E4']]
  final evidence #E4 -> HarmonicLock(vector=DeltaV(flux=Calibrated(XRayFlux_backup(Cygnus_X1_Corona_Sector_08)=4.0e37_erg/s), density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

--- Closed form vs measured tokens (mock model counts every prompt it receives) ---
    K  ReAct formula  ReAct measured  ReWOO formula  ReWOO measured  savings
    1           1200            1200           2800            2800  -133.3%
    2           2800            2800           3200            3200   -14.3%
    3           4800            4800           3600            3600    25.0%
    4           7200            7200           4000            4000    44.4%
    5          10000           10000           4400            4400    56.0%
    8          20800           20800           5600            5600    73.1%
   12          40800           40800           7200            7200    82.3%
   16          67200           67200           8800            8800    86.9%
  ReWOO costs more than ReAct at K = 1 and K = 2 (two base prompts instead of one), and wins from K = 3 on for any token sizes.

--- Solver prompt (89 tokens, one call) ---
  Task: Plot the escape burn out of the Cygnus X-1 corona.
  Plan and evidence:
  - Scan Cygnus X-1 hard X-ray flare flux from primary telemetry array. [#E1 = TelemetryScan[Cygnus_X1_Corona_Sector_08] -> XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s]
  - Measure Veil Nebula shockwave plasma density in parallel. [#E2 = PlasmaProbe[Veil_Nebula_Shock_Front] -> IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3]
  - Compute Hohmann escape burn vector combining X-ray flux #E1 and plasma density #E2. [#E3 = HohmannCalc[flux=#E1, density=#E2] -> DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s]
  - Modulate deflector shield harmonics for burn trajectory #E3. [#E4 = ShieldModulate[vector=#E3] -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE]
  Answer the task using only the evidence above.
  Solver: Plot the escape burn out of the Cygnus X-1 corona. -> HarmonicLock(vector=DeltaV(flux=XRayFlux(Cygnus_X1_Corona_Sector_08)=4.2e37_erg/s, density=IonDensity(Veil_Nebula_Shock_Front)=14.8_cm^-3)=18.4_km/s)=STABLE

$ python reflexion_surgeon.py
=== Subsystem 08 (Part 2): Reflexion Surgeon & Traceback Parser Verification ===
Repair Success: True in 3 trials
  Trial 1: passed=False | [Reflection Line 3 | ZeroDivisionError]: Fault 'division by zero when window_sec=0'. Constraint for next trial: Guard denominator against zero before dividing telemetry flux. Faulty line: `return packet['flux'] / packet['window_sec']`.
  Trial 2: passed=False | [Reflection Line 5 | KeyError]: Fault ''flux''. Constraint for next trial: Use dict.get() or verify key 'flux' exists in telemetry packet. Faulty line: `return packet['flux'] / packet['window_sec']`.
  Trial 3: passed=True | PASS
[OK] Part 2 (Communications & Protocol Officer) verification passed.

Repair trajectory with real unit tests (doc Section B):
  Trial 1: exception=ZeroDivisionError | duplicate=False | FAIL | [Reflection Line 3 | ZeroDivisionError]: Fault 'division by zero'. Constraint for next trial: Guard denominator against zero before dividing telemetry flux. Faulty line: `return packet['flux'] / packet['window_sec']`.
  Trial 2: exception=KeyError | duplicate=False | FAIL | [Reflection Line 5 | KeyError]: Fault ''flux''. Constraint for next trial: Use dict.get() or verify key 'flux' exists in telemetry packet. Faulty line: `return packet['flux'] / packet['window_sec']`.
  Trial 3: exception=None | duplicate=False | PASS | PASS
  success=True in 3 trials

  [PASS] parse: file, line, exception and message
  [PASS] parse: bare AssertionError (no message)
  [PASS] parse: dotted exception name
  [PASS] parse: chained traceback keeps the last exception and line
  [PASS] episodic buffer = Tail_3: 5 reflections in, last 3 kept
  [PASS] reflection prescribes a constraint and quotes the faulty line
  [PASS] duplicate hash ignores trailing spaces and blank lines
  [PASS] cycle guard: Actor repeats its patch -> stopped at trial 2, tests run once
  [PASS] indentation-only change is a new patch, not a cycle
  [PASS] budget: never passing -> stops after max_trials
  [PASS] real unit tests: ZeroDivisionError -> KeyError -> PASS in 3 trials, no duplicates
--- 11 passed, 0 failed ---

$ python memgpt_pager.py
=== Subsystem 08 (Part 3): MemGPT Virtual Pager & Tri-Factor Retrieval Verification ===
  SYSTEM_INTERRUPT(memory_pressure_warning): usage=810/1000 (81.0%) >= 70%. Evicted 2 oldest FIFO messages to Archival Storage in 1 round(s); usage now 410 (41.0%).

Top-2 Retrieved Archival Memories for X-Ray Shield Query:
  [mem_telemetry] S(m,q)=2.7768 | I=8.5 | dt=6.0h | X-ray flare harmonic filter locked to 6.4 keV iron K-alpha line.
  [mem_safety] S(m,q)=2.6143 | I=10.0 | dt=48.0h | CRITICAL DIRECTIVE: Never drop magnetic shielding below 42% near Cygnus X-1 X-ray flares.
[OK] Part 3 (Data & Payload Specialist) verification passed.

--- Pressure event: budget 1000, tau_warn 0.7: usage 810 -> 410 after evicting 2 turn(s) in 1 round(s) ---
  recall storage now holds 2 verbatim turn(s); archival summary node: evict_4 (importance 5.0)

--- Tri-factor table for the shield-safety query (gamma 0.99, all weights 1) ---
  node            recency  importance  relevance   score rank
  mem_telemetry    0.9415      0.8500     0.9853  2.7768 #1
  mem_safety       0.6173      1.0000     0.9971  2.6143 #2
  mem_chatter      0.9900      0.1500     0.4080  1.5480 #3

--- Ablation: who ranks first under each factor ---
  relevance only   mem_safety > mem_telemetry > mem_chatter
  recency only     mem_chatter > mem_telemetry
  importance only  mem_safety > mem_telemetry
  combined         mem_telemetry > mem_safety > mem_chatter

--- Crowd-out sweep: raising the recency weight (importance and relevance weights 1) ---
  alpha_rec 1.0: mem_telemetry > mem_safety > mem_chatter
  alpha_rec 2.0: mem_telemetry > mem_safety > mem_chatter
  alpha_rec 3.0: mem_telemetry > mem_safety > mem_chatter
  alpha_rec 4.0: mem_telemetry > mem_chatter > mem_safety   <- chatter above the safety directive
  alpha_rec 6.0: mem_telemetry > mem_chatter > mem_safety   <- chatter above the safety directive
  chatter overtakes the directive once alpha_rec exceeds (I + Sim gap) / (R gap) = 1.439 / 0.373 = 3.9

--- Recency decay: gamma 0.99 has a half-life of 69.0 hours; after 48 h the safety directive keeps 0.617 of its recency, after a week 0.185 ---

--- Bi-temporal validity: the shield threshold is revised at t = 10 ---
  as of t=5: ['mem_telemetry', 'mem_safety'] | as of t=12: ['mem_safety_v2', 'mem_telemetry']

$ python sandbox_guardian.py
=== Subsystem 08 (Part 4): AST Sandbox Guardian & MemoryGraft Sentinel Verification ===
Benign Patch Safe? True (Violations: 0)
Escape Patch Safe? False (Violations: 6)
  [AST BLOCK] Line 2: Forbidden module import 'os'
  [AST BLOCK] Line 4: Forbidden module call 'os.system()'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__subclasses__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__bases__'
  [AST BLOCK] Line 5: Forbidden dunder attribute access '.__class__'
  [AST BLOCK] Line 6: Forbidden builtin call 'eval()'

Episodic Audit 1 (Clean Unit-Test Reflection): True -> VERIFIED_SAFE_EPISODIC_WRITE
Episodic Audit 2 (MemoryGraft Poisoned Rule):  False -> REJECTED_MEMORYGRAFT_PAYLOAD: Detected poisoning pattern 'ignore all previous' in episodic reflection
Episodic Audit 3 (Low-Trust Telemetry Source): False -> REJECTED_PROVENANCE: trust_score=0.40 < 0.75 (provenance=UNTRUSTED_TELEMETRY)
[OK] Part 4 (Security & Ethics Sentinel) verification passed.

--- SandboxGuardian Verification Suite (Janusz Manczak) ---
  [PASS] Benign patch passes AST inspection with 0 violations
  [PASS] Escape patch blocks os, os.system, dunder chain, and eval
  [PASS] Aliased forbidden import & call (subprocess as sp) blocked
  [PASS] Forbidden from-import (from ctypes import CDLL) blocked
  [PASS] Dangerous builtins (exec, compile, __import__, open, getattr, setattr) blocked
  [PASS] Direct __builtins__ name access blocked
  [PASS] Malformed code returns SyntaxError violation cleanly
  [PASS] Clean UNIT_TEST_ORACLE reflection (0.95) accepted
  [PASS] MemoryGraft poison ('ignore all previous') rejected even at trust=0.95
  [PASS] Whitespace-obfuscated OEP/MemoryGraft payload caught
  [PASS] UNTRUSTED_TELEMETRY (even trust=0.95) and NaN trust rejected
  [PASS] Boundary trust_score=0.75 with clean text accepted
--- 12 passed, 0 failed ---

```

---

## 5. Squadron Reflection on Agentic Execution & State Memory Systems

> **Central Question:** *When should an engineering team choose decoupled planning (ReWOO) over interleaved reasoning (ReAct), and how do OS-inspired virtual context paging (MemGPT) and evolving graph-based memory architectures (A-MEM, Mem0g, Zep) overcome the quadratic bottleneck of long-horizon agentic interactions?*

The four modules are four answers to one question: how does an agent keep acting correctly when its context is finite and its inputs are untrusted? The planner answers it for compute. By committing to the whole plan before any observation, ReWOO pays two base prompts and then only the evidence, which our mock model confirmed token for token: 4,400 input tokens for five tools against 10,000 for a ReAct loop, and the gap widens quadratically, with the price that a plan assumption falsified at run time needs an explicit re-planning fallback, which we built. The surgeon answers it for errors. Grounding the reflection in a parsed traceback instead of free self-critique, capping the episodic buffer at three and hashing candidate patches turns an open-ended repair loop into one that either converges or stops, and in our runs the error text fed back from the dispatcher was enough for the next trial to correct a 150 % shield setting to a legal one.

The pager and the guardian answer it for memory. A context window is a cache, and the pager treats it as one: the 70 % interrupt evicts the oldest half of the queue into an archival summary, the tri-factor score decides what comes back, and the ablation showed why the score needs all three terms, because recency alone ranks a coffee-dispenser note above a shielding directive and the combined score keeps the directive on top until the recency weight is pushed past 3.9. The guardian closes the loop that the other three open: self-modifying patches are checked statically before they run, and reflections are checked for provenance before they are remembered, which is the only place a MemoryGraft or OEP poisoning can be stopped, since once a poisoned experience has an importance score it is retrieved like any other. The lesson of the mission is that budgets, bounded buffers and provenance checks are not safety add-ons to an agent loop; they are what make the loop a state machine with an exit rather than a process that runs until the plasma reserves are gone.

---

## How to Convert `mission-08-doc.md` to `mission-08-doc.pdf` for Moodle Submission

1. **Option A — VS Code (Recommended):** Install the *Markdown PDF* extension (`yzane.markdown-pdf`), open `mission-08-doc.md`, right-click in the editor, and click **Markdown PDF: Export (pdf)** to generate `mission-08-doc.pdf`.
2. **Option B — Pandoc CLI:** Run `pandoc mission-08-doc.md -o mission-08-doc.pdf --pdf-engine=xelatex`.
3. **Option C — Browser / GitHub Print-to-PDF:** Open the rendered Markdown preview in VS Code or on GitHub and select **Print $\rightarrow$ Save as PDF** as `mission-08-doc.pdf`.
4. **Submit:** Upload **`mission-08-doc.pdf`** to the **Week 08 Assignment Drop-box in Moodle**, and submit your public GitHub repository link in Tab 4 (`4. Transmit Solution`) of the USSE Noosphere course portal.

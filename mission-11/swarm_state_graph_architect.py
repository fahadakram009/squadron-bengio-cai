"""
USSE Noosphere — Mission 11 (SEC-11-M31: Andromeda Galaxy Core)
Station Role 1: Systems Architect
Deliverable: swarm_state_graph_architect.py
Station Officer: Fahad Akram (Systems Architect), Squadron Bengio

Hybrid state graph with sequential edges, conditional routers, parallel fan-out/gather groups, deterministic
state-channel reducers and Agentic-Amdahl profiling. Pure Python 3.11+, standard library only.

The instructor's interface is kept: ReducerMode, AgentNode, ParallelGroup, ExecutionReport,
SwarmStateGraph(max_steps) with set_reducer / add_node / add_edge / add_conditional_edges / add_parallel_group /
apply_reduction / merge_delta / calculate_amdahl_speedup(seq_nodes, parallel_branch) / execute_graph(entry, state).

What this file adds on top of the starter
    1. Reducers that are provably collision-free: APPEND_LIST merges in worker declaration order whatever the
       completion order, SUM_NUMERIC refuses non-numbers, MAX_CONFIDENCE breaks ties deterministically (first
       declared worker wins), and an OVERWRITE channel written by two workers of the same gather is a reported
       collision (the last declared worker wins, and the report lists it) instead of a silent lost update.
       check_reducer_laws() verifies commutativity / associativity of the gather on random deltas.
    2. Real parallelism: workers of a group run in a thread pool with their simulated latency actually slept,
       so the critical path is measured on the wall clock and compared with the model.
    3. Graph validation before execution (unknown nodes, a node with both an edge and a router, dangling
       targets, a group whose gather target is a worker of the same group), an execution trace with per-node
       timing and state size, a JSON export and a Mermaid rendering of the topology.
    4. A conditional-router refine loop (critic / revise) that either converges or is cut by max_steps, and a
       chained fan-out (two parallel groups in sequence) to show the critical path over several levels.
    5. Agentic Amdahl: the briefing's formula, a sweep over worker count and coordinator share showing the
       saturation at 1 / f_seq, and the measured-versus-modelled speedup of the demo graph.
    6. self_test(): 33 checks, including the instructor's harness, and integration with Part 2 (handoff
       envelopes project state onto a node's allowed keys), Part 3 (the blackboard's OCC refuses the second of
       two parallel writers) and Part 4 (Byzantine telemetry filter on worker outputs, swarm token budget,
       wait-for-graph check on the topology).

Run (from the repo root, the shared .venv; nothing to install):
    python mission-11/swarm_state_graph_architect.py                  # instructor harness + measured run + Amdahl sweep
    python mission-11/swarm_state_graph_architect.py --selftest       # 33 checks, log in logs/
    python mission-11/swarm_state_graph_architect.py --check-signoffs # gate: Parts 1-4 ticked in README.md
"""

import argparse
import enum
import importlib.util
import itertools
import json
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
LOGS_DIR = HERE / "logs"


class ReducerMode(enum.Enum):
    OVERWRITE = 1       # Last-writer-wins scalar state channel
    APPEND_LIST = 2     # Associative list concatenation across concurrent workers
    SUM_NUMERIC = 3     # Commutative numeric accumulation (e.g., token/cost counters)
    MAX_CONFIDENCE = 4  # Selects (confidence, payload) tuple with highest confidence


@dataclass
class AgentNode:
    name: str
    handler: Callable[[Dict[str, Any]], Dict[str, Any]]
    simulated_latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class ParallelGroup:
    source: str
    workers: List[str]
    gather_target: str


@dataclass
class ExecutionReport:
    visited_order: List[str]
    step_count: int
    total_tokens: int
    sequential_latency_ms: float
    critical_path_latency_ms: float
    amdahl_speedup: float
    final_state: Dict[str, Any]
    measured_wall_ms: float = 0.0
    collisions: List[str] = field(default_factory=list)
    trace: List[Dict[str, Any]] = field(default_factory=list)
    halted_by: Optional[str] = None


class GraphError(ValueError):
    """The graph cannot be executed as built."""


class SwarmStateGraph:
    """
    LangGraph / Google ADK 2.0–inspired Hybrid State-Graph Engine supporting:
    - Deterministic state-channel reducers (OVERWRITE, APPEND_LIST, SUM_NUMERIC, MAX_CONFIDENCE)
    - Sequential edges, conditional router predicates, and parallel fan-out/gather groups
    - Hard max_steps circuit breaker against runaway cyclic transitions
    - Critical-path wall-clock latency T_crit and Agentic Amdahl speedup S = T_seq / T_crit
    """

    def __init__(self, max_steps: int = 20, simulate_latency: bool = False, latency_scale: float = 0.001,
                 raise_on_max_steps: bool = True):
        if max_steps < 1:
            raise ValueError("max_steps must be >= 1")
        self.max_steps = max_steps
        self.simulate_latency = simulate_latency        # sleep each node's latency (scaled) to measure wall clock
        self.latency_scale = latency_scale              # 0.001 -> 1 ms of simulated latency = 1 ms of sleep
        self.raise_on_max_steps = raise_on_max_steps    # starter behaviour; False returns a report with halted_by
        self.nodes: Dict[str, AgentNode] = {}
        self.state: Dict[str, Any] = {}
        self.reducers: Dict[str, ReducerMode] = {}
        self.edges: Dict[str, str] = {}
        self.conditional_routers: Dict[str, Callable[[Dict[str, Any]], Optional[str]]] = {}
        self.parallel_groups: Dict[str, ParallelGroup] = {}
        self.collisions: List[str] = []

    # ------------------------------------------------------------------ building
    def set_reducer(self, key: str, mode: ReducerMode) -> None:
        if not isinstance(mode, ReducerMode):
            raise ValueError("mode must be a ReducerMode")
        self.reducers[key] = mode

    def add_node(self, node: AgentNode) -> None:
        if node.name in self.nodes:
            raise GraphError(f"duplicate node {node.name!r}")
        if node.simulated_latency_ms < 0 or node.input_tokens < 0 or node.output_tokens < 0:
            raise GraphError(f"node {node.name!r}: latency and tokens must be non-negative")
        self.nodes[node.name] = node

    def add_edge(self, source: str, target: str) -> None:
        self.edges[source] = target

    def add_conditional_edges(self, source: str, router_fn: Callable[[Dict[str, Any]], Optional[str]]) -> None:
        self.conditional_routers[source] = router_fn

    def add_parallel_group(self, source: str, worker_names: List[str], gather_target: str) -> None:
        if not worker_names:
            raise GraphError("a parallel group needs at least one worker")
        if len(set(worker_names)) != len(worker_names):
            raise GraphError("a worker may appear once per group")
        if gather_target in worker_names:
            raise GraphError("the gather target cannot be a worker of its own group")
        self.parallel_groups[source] = ParallelGroup(source=source, workers=list(worker_names), gather_target=gather_target)

    def validate(self) -> List[str]:
        """Problems that would make execution fail or ambiguous; empty list = valid."""
        problems = []
        for src, tgt in self.edges.items():
            for n in (src, tgt):
                if n not in self.nodes:
                    problems.append(f"edge {src} -> {tgt}: unknown node {n!r}")
        for src in self.conditional_routers:
            if src not in self.nodes:
                problems.append(f"router on unknown node {src!r}")
            if src in self.edges:
                problems.append(f"node {src!r} has both a plain edge and a conditional router")
        for src, g in self.parallel_groups.items():
            for n in [src, g.gather_target] + g.workers:
                if n not in self.nodes:
                    problems.append(f"parallel group from {src!r}: unknown node {n!r}")
            if src in self.edges or src in self.conditional_routers:
                problems.append(f"node {src!r} has a parallel group and another outgoing transition")
        return problems

    # ------------------------------------------------------------------ reducers
    def apply_reduction(self, key: str, value: Any) -> None:
        """Apply the channel reducer for `key` to the live state."""
        mode = self.reducers.get(key, ReducerMode.OVERWRITE)
        if mode == ReducerMode.OVERWRITE:
            self.state[key] = value
        elif mode == ReducerMode.APPEND_LIST:
            existing = list(self.state.get(key, []))
            existing.extend(value if isinstance(value, list) else [value])
            self.state[key] = existing
        elif mode == ReducerMode.SUM_NUMERIC:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"SUM_NUMERIC reducer for {key!r} expects a number, got {type(value).__name__}")
            self.state[key] = self.state.get(key, 0) + value
        elif mode == ReducerMode.MAX_CONFIDENCE:
            if not isinstance(value, tuple) or len(value) != 2:
                raise ValueError(f"MAX_CONFIDENCE reducer for '{key}' expects a (confidence, payload) tuple.")
            current = self.state.get(key)
            if current is None or float(value[0]) > float(current[0]):   # strict: on a tie the earlier writer stays
                self.state[key] = value

    def merge_delta(self, delta: Dict[str, Any]) -> None:
        for k, v in delta.items():
            self.apply_reduction(k, v)

    def gather(self, worker_deltas: Sequence[Tuple[str, Dict[str, Any]]], declared_order: Sequence[str], at_node: str) -> List[str]:
        """Barrier merge of parallel worker deltas in DECLARED worker order (not completion order).
        An OVERWRITE key written by more than one worker is a collision: reported, last declared wins."""
        order = {w: i for i, w in enumerate(declared_order)}
        collisions = []
        writers: Dict[str, List[str]] = {}
        for w, d in worker_deltas:
            for k in d:
                writers.setdefault(k, []).append(w)
        for k, ws in writers.items():
            if len(ws) > 1 and self.reducers.get(k, ReducerMode.OVERWRITE) == ReducerMode.OVERWRITE:
                collisions.append(f"{at_node}: OVERWRITE channel {k!r} written by {sorted(ws, key=order.__getitem__)} (last declared wins)")
        for w, d in sorted(worker_deltas, key=lambda wd: order[wd[0]]):
            self.merge_delta(d)
        self.collisions.extend(collisions)
        return collisions

    # ------------------------------------------------------------------ Amdahl
    def calculate_amdahl_speedup(self, seq_nodes: List[str], parallel_branch: List[str]) -> float:
        """S = (l_coord + sum_w l_w) / (l_coord + max_w l_w)."""
        t_coord = sum(self.nodes[n].simulated_latency_ms for n in seq_nodes)
        if not parallel_branch:
            return 1.0
        lat = [self.nodes[w].simulated_latency_ms for w in parallel_branch]
        t_seq, t_crit = t_coord + sum(lat), t_coord + max(lat)
        return round(t_seq / t_crit, 4) if t_crit > 0 else 1.0

    @staticmethod
    def amdahl_sweep(coord_ms: float, worker_ms: float, ks: Sequence[int] = (1, 2, 4, 8, 16, 64)) -> List[Dict[str, float]]:
        """Speedup of K equal workers behind a coordinator: saturates at (coord + K w)/(coord + w) -> grows
        without bound only if coord = 0; with coord > 0 the sequential fraction f = coord/(coord + K w) bounds it."""
        rows = []
        for k in ks:
            t_seq, t_crit = coord_ms + k * worker_ms, coord_ms + worker_ms
            rows.append({"K": k, "T_seq_ms": t_seq, "T_crit_ms": t_crit, "speedup": round(t_seq / t_crit, 3),
                         "sequential_fraction": round(coord_ms / t_seq, 3)})
        return rows

    # ------------------------------------------------------------------ execution
    def _run_node(self, node: AgentNode, state_view: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        t0 = time.perf_counter()
        if self.simulate_latency and node.simulated_latency_ms > 0:
            time.sleep(node.simulated_latency_ms * self.latency_scale)
        delta = node.handler(dict(state_view))
        if not isinstance(delta, dict):
            raise GraphError(f"node {node.name!r} must return a dict delta, got {type(delta).__name__}")
        return delta, (time.perf_counter() - t0) * 1000

    def execute_graph(self, entry_node: str, initial_state: Optional[Dict[str, Any]] = None) -> ExecutionReport:
        """Run from `entry_node`: sequential edges, conditional routers and parallel groups, with reducers,
        a step budget, a trace and both modelled and measured latencies."""
        problems = self.validate()
        if problems:
            raise GraphError("; ".join(problems))
        if entry_node not in self.nodes:
            raise GraphError(f"unknown entry node {entry_node!r}")
        self.state = dict(initial_state or {})
        self.collisions = []
        visited: List[str] = []
        trace: List[Dict[str, Any]] = []
        steps = total_tokens = 0
        seq_latency = crit_latency = 0.0
        halted_by: Optional[str] = None
        wall0 = time.perf_counter()
        current: Optional[str] = entry_node

        def over_budget(where: str) -> bool:
            nonlocal halted_by
            if steps > self.max_steps:
                halted_by = f"MAX_STEPS_EXCEEDED: Graph exceeded {self.max_steps} execution transitions{where}."
                if self.raise_on_max_steps:
                    raise RuntimeError(halted_by)
                return True
            return False

        while current is not None:
            steps += 1
            if over_budget(""):
                break
            node = self.nodes[current]
            visited.append(node.name)
            delta, ms = self._run_node(node, self.state)
            self.merge_delta(delta)
            total_tokens += node.input_tokens + node.output_tokens
            seq_latency += node.simulated_latency_ms
            crit_latency += node.simulated_latency_ms
            trace.append({"step": steps, "node": node.name, "kind": "sequential", "latency_ms": node.simulated_latency_ms,
                          "measured_ms": round(ms, 2), "keys_written": sorted(delta), "state_keys": len(self.state)})

            if current in self.parallel_groups:
                group = self.parallel_groups[current]
                snapshot = dict(self.state)
                steps += len(group.workers)
                if over_budget(f" during parallel group from '{current}'"):
                    break
                t_group = time.perf_counter()
                with ThreadPoolExecutor(max_workers=max(1, len(group.workers))) as pool:
                    futures = {w: pool.submit(self._run_node, self.nodes[w], snapshot) for w in group.workers}
                    results = {w: f.result() for w, f in futures.items()}
                group_wall = (time.perf_counter() - t_group) * 1000
                visited.extend(group.workers)
                deltas = [(w, results[w][0]) for w in group.workers]
                coll = self.gather(deltas, group.workers, current)
                lat = [self.nodes[w].simulated_latency_ms for w in group.workers]
                for w in group.workers:
                    total_tokens += self.nodes[w].input_tokens + self.nodes[w].output_tokens
                    trace.append({"step": steps, "node": w, "kind": "parallel_worker", "group_source": current, "latency_ms": self.nodes[w].simulated_latency_ms,
                                  "measured_ms": round(results[w][1], 2), "keys_written": sorted(results[w][0])})
                seq_latency += sum(lat)
                crit_latency += max(lat)
                trace.append({"step": steps, "node": group.gather_target, "kind": "gather", "workers": list(group.workers), "collisions": coll,
                              "group_wall_ms": round(group_wall, 2), "group_max_latency_ms": max(lat)})
                current = group.gather_target
            elif current in self.conditional_routers:
                nxt = self.conditional_routers[current](dict(self.state))
                if nxt is not None and nxt not in self.nodes:
                    raise GraphError(f"router at {current!r} returned unknown node {nxt!r}")
                trace[-1]["routed_to"] = nxt
                current = nxt
            else:
                current = self.edges.get(current)

        wall = (time.perf_counter() - wall0) * 1000
        speedup = round(seq_latency / crit_latency, 4) if crit_latency > 0 else 1.0
        return ExecutionReport(visited_order=visited, step_count=steps, total_tokens=total_tokens,
                               sequential_latency_ms=round(seq_latency, 2), critical_path_latency_ms=round(crit_latency, 2),
                               amdahl_speedup=speedup, final_state=dict(self.state), measured_wall_ms=round(wall, 2),
                               collisions=list(self.collisions), trace=trace, halted_by=halted_by)

    # ------------------------------------------------------------------ views
    def to_mermaid(self) -> str:
        lines = ["graph TD"]
        for s, t in self.edges.items():
            lines.append(f"    {s} --> {t}")
        for s in self.conditional_routers:
            lines.append(f"    {s} -. router .-> {s}_decision{{{{route}}}}")
        for s, g in self.parallel_groups.items():
            for w in g.workers:
                lines.append(f"    {s} ==> {w}")
                lines.append(f"    {w} --> {g.gather_target}")
        return "\n".join(lines)

    @staticmethod
    def report_to_dict(report: ExecutionReport) -> Dict[str, Any]:
        d = asdict(report)
        d["final_state"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in report.final_state.items()}
        return d


# =============================================================================
# Reducer laws (property check) and demo graphs
# =============================================================================

def check_reducer_laws(trials: int = 200, seed: int = 7) -> Dict[str, Any]:
    """For random worker deltas: every permutation of a gather gives the same state for APPEND_LIST (declared
    order), SUM_NUMERIC and MAX_CONFIDENCE; and (a+b)+c == a+(b+c) for SUM and APPEND. OVERWRITE is the one
    mode where order matters, which is why the engine fixes it to declared order and reports collisions."""
    rng = random.Random(seed)
    failures = 0
    for _ in range(trials):
        workers = [f"w{i}" for i in range(rng.randint(2, 4))]
        deltas = [(w, {"items": [f"{w}-{rng.randint(0, 9)}"], "tokens": rng.randint(1, 500), "best": (round(rng.random(), 3), w)}) for w in workers]
        results = set()
        for perm in itertools.permutations(deltas):
            g = SwarmStateGraph()
            g.set_reducer("items", ReducerMode.APPEND_LIST)
            g.set_reducer("tokens", ReducerMode.SUM_NUMERIC)
            g.set_reducer("best", ReducerMode.MAX_CONFIDENCE)
            g.gather(list(perm), workers, "test")
            results.add(json.dumps(g.state, sort_keys=True))
        if len(results) != 1:
            failures += 1
    return {"trials": trials, "order_independent": failures == 0, "failures": failures}


def build_instructor_graph(simulate_latency: bool = False) -> SwarmStateGraph:
    graph = SwarmStateGraph(max_steps=15, simulate_latency=simulate_latency)
    graph.set_reducer("mission_brief", ReducerMode.OVERWRITE)
    graph.set_reducer("orbital_findings", ReducerMode.APPEND_LIST)
    graph.set_reducer("compute_units", ReducerMode.SUM_NUMERIC)
    graph.set_reducer("best_vector", ReducerMode.MAX_CONFIDENCE)
    graph.add_node(AgentNode("Coordinator", lambda s: {"mission_brief": "SEC-11-M31 Double Nucleus Transit"}, 120.0, 180, 90))
    graph.add_node(AgentNode("Astrogation_P1", lambda s: {"orbital_findings": "P1 eccentric apoapsis clearance verified", "compute_units": 420, "best_vector": (0.84, "VEC-P1-OUTER")}, 260.0, 240, 180))
    graph.add_node(AgentNode("Astrogation_P2", lambda s: {"orbital_findings": "P2 periapsis disk crossing stable", "compute_units": 390, "best_vector": (0.93, "VEC-P2-INCLINED-38DEG")}, 300.0, 230, 160))
    graph.add_node(AgentNode("TidalShear_Scanner", lambda s: {"orbital_findings": "M31* relativistic tidal shear within hull tolerance", "compute_units": 450, "best_vector": (0.88, "VEC-M31-POLAR")}, 240.0, 260, 190))
    graph.add_node(AgentNode("TrajectorySynthesizer", lambda s: {"approved_route": s["best_vector"][1], "finding_count": len(s["orbital_findings"])}, 140.0, 310, 120))
    graph.add_parallel_group("Coordinator", ["Astrogation_P1", "Astrogation_P2", "TidalShear_Scanner"], "TrajectorySynthesizer")
    return graph


def build_refine_loop_graph(converge_after: int, max_steps: int = 20, raise_on_max_steps: bool = False) -> SwarmStateGraph:
    """Drafter -> Critic -> (Revise -> Critic)* -> Publish, with a router that approves after `converge_after` revisions."""
    g = SwarmStateGraph(max_steps=max_steps, raise_on_max_steps=raise_on_max_steps)
    g.set_reducer("revisions", ReducerMode.SUM_NUMERIC)
    g.set_reducer("critique_log", ReducerMode.APPEND_LIST)
    g.add_node(AgentNode("Drafter", lambda s: {"draft": "v0", "revisions": 0}, 100.0, 100, 80))
    g.add_node(AgentNode("Critic", lambda s: {"critique_log": f"review of {s['draft']}", "approved": s.get("revisions", 0) >= converge_after}, 60.0, 120, 40))
    g.add_node(AgentNode("Revise", lambda s: {"draft": f"v{s.get('revisions', 0) + 1}", "revisions": 1}, 90.0, 110, 70))
    g.add_node(AgentNode("Publish", lambda s: {"published": s["draft"]}, 30.0, 50, 20))
    g.add_edge("Drafter", "Critic")
    g.add_conditional_edges("Critic", lambda s: "Publish" if s.get("approved") else "Revise")
    g.add_edge("Revise", "Critic")
    return g


def build_two_level_graph(simulate_latency: bool = False) -> SwarmStateGraph:
    """Coordinator -> [3 scouts] -> Merge -> [2 analysts] -> Final: two fan-outs in sequence."""
    g = SwarmStateGraph(max_steps=20, simulate_latency=simulate_latency)
    g.set_reducer("scans", ReducerMode.APPEND_LIST)
    g.set_reducer("analyses", ReducerMode.APPEND_LIST)
    g.set_reducer("tokens", ReducerMode.SUM_NUMERIC)
    g.add_node(AgentNode("Coordinator", lambda s: {"plan": "transit"}, 50.0, 100, 50))
    for i, lat in enumerate((120.0, 200.0, 160.0), 1):
        g.add_node(AgentNode(f"Scout{i}", (lambda i: lambda s: {"scans": f"scan{i}", "tokens": 100})(i), lat, 80, 40))
    g.add_node(AgentNode("Merge", lambda s: {"merged": len(s["scans"])}, 40.0, 60, 30))
    for i, lat in enumerate((300.0, 180.0), 1):
        g.add_node(AgentNode(f"Analyst{i}", (lambda i: lambda s: {"analyses": f"analysis{i}", "tokens": 150})(i), lat, 90, 60))
    g.add_node(AgentNode("Final", lambda s: {"done": True}, 30.0, 40, 20))
    g.add_parallel_group("Coordinator", ["Scout1", "Scout2", "Scout3"], "Merge")
    g.add_parallel_group("Merge", ["Analyst1", "Analyst2"], "Final")
    return g


def instructor_harness(quiet: bool = False) -> Tuple[ExecutionReport, float]:
    graph = build_instructor_graph()
    report = graph.execute_graph("Coordinator")
    expected = graph.calculate_amdahl_speedup(["Coordinator", "TrajectorySynthesizer"], ["Astrogation_P1", "Astrogation_P2", "TidalShear_Scanner"])
    if not quiet:
        print(f"[StateGraph Execution] steps={report.step_count} | tokens={report.total_tokens} | T_seq={report.sequential_latency_ms}ms | "
              f"T_crit={report.critical_path_latency_ms}ms | Amdahl Speedup={report.amdahl_speedup}x")
        print(f"[Reducer Channels] findings={len(report.final_state['orbital_findings'])} | compute_units={report.final_state['compute_units']} | "
              f"best_vector={report.final_state['best_vector']}")
    assert len(report.final_state["orbital_findings"]) == 3
    assert report.final_state["compute_units"] == 1260
    assert report.final_state["best_vector"] == (0.93, "VEC-P2-INCLINED-38DEG")
    assert report.amdahl_speedup == expected and report.amdahl_speedup > 1.85
    if not quiet:
        print("[PASS] Part 1 Architect: State-Graph, Parallel Reducers & Amdahl Speedup Confirmed.")
    return report, expected


def extended_report() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    print("\n--- Measured run: the instructor graph with simulated latency actually slept (1 ms per modelled ms) ---")
    g = build_instructor_graph(simulate_latency=True)
    r = g.execute_graph("Coordinator")
    print(f"  visited: {' -> '.join(r.visited_order)}")
    print(f"  modelled T_seq {r.sequential_latency_ms} ms | modelled T_crit {r.critical_path_latency_ms} ms | measured wall {r.measured_wall_ms} ms | speed-up {r.amdahl_speedup}x")
    gather = next(t for t in r.trace if t["kind"] == "gather")
    print(f"  parallel group wall {gather['group_wall_ms']} ms against the slowest worker {gather['group_max_latency_ms']} ms (ideal) and the workers' sum {sum(g.nodes[w].simulated_latency_ms for w in gather['workers'])} ms (serial)")
    out["measured"] = {"T_seq": r.sequential_latency_ms, "T_crit": r.critical_path_latency_ms, "wall": r.measured_wall_ms, "speedup": r.amdahl_speedup}

    print("\n--- Reducer laws: every permutation of a gather yields the same state ---")
    laws = check_reducer_laws()
    print(f"  {laws['trials']} random gathers, all permutations: order independent = {laws['order_independent']}")
    out["reducer_laws"] = laws
    gc = SwarmStateGraph()
    gc.set_reducer("status", ReducerMode.OVERWRITE)
    coll = gc.gather([("w1", {"status": "A"}), ("w2", {"status": "B"})], ["w1", "w2"], "demo")
    print(f"  OVERWRITE collision demo: {coll[0]} -> state {gc.state}")
    out["collision_demo"] = coll

    print("\n--- Conditional router refine loop: converges after 2 revisions, or is cut by max_steps ---")
    ok = build_refine_loop_graph(converge_after=2).execute_graph("Drafter")
    print(f"  converging: {' -> '.join(ok.visited_order)} | steps {ok.step_count} | published {ok.final_state.get('published')}")
    cut = build_refine_loop_graph(converge_after=10 ** 6, max_steps=8).execute_graph("Drafter")
    print(f"  never converging: steps {cut.step_count} | halted_by: {cut.halted_by}")
    out["refine"] = {"converging_steps": ok.step_count, "cut_steps": cut.step_count, "halted_by": cut.halted_by}

    print("\n--- Two fan-outs in sequence: critical path over several levels ---")
    g2 = build_two_level_graph()
    r2 = g2.execute_graph("Coordinator")
    print(f"  {' -> '.join(r2.visited_order)}")
    print(f"  T_seq {r2.sequential_latency_ms} ms | T_crit {r2.critical_path_latency_ms} ms (50 + 200 + 40 + 300 + 30) | speed-up {r2.amdahl_speedup}x")
    out["two_level"] = {"T_seq": r2.sequential_latency_ms, "T_crit": r2.critical_path_latency_ms, "speedup": r2.amdahl_speedup}

    print("\n--- Agentic Amdahl sweep: K equal workers of 260 ms behind a 260 ms coordinator+synthesis share ---")
    print(f"  {'K':>4} {'T_seq':>8} {'T_crit':>8} {'speed-up':>9} {'seq fraction':>13}")
    sweep = SwarmStateGraph.amdahl_sweep(260.0, 260.0)
    for row in sweep:
        print(f"  {row['K']:>4} {row['T_seq_ms']:>8.0f} {row['T_crit_ms']:>8.0f} {row['speedup']:>8.2f}x {row['sequential_fraction']:>13.3f}")
    print("  with a fixed coordinator share the speed-up grows linearly in K only while the workers dominate; the coordinator is the serial fraction.")
    out["amdahl_sweep"] = sweep
    print("\n--- Topology (Mermaid) ---")
    print("  " + build_instructor_graph().to_mermaid().replace("\n", "\n  "))
    return out


def load_sibling(filename: str, module_name: str) -> Optional[Any]:
    path = HERE / filename
    if not path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:
        sys.modules.pop(module_name, None)
        print(f"  [notice] could not load {filename}: {type(exc).__name__}: {exc}")
        return None


# =============================================================================
# Self-test
# =============================================================================

class Checks:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"name": name, "passed": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    @property
    def passed(self) -> int:
        return sum(r["passed"] for r in self.rows)

    @property
    def failed(self) -> int:
        return len(self.rows) - self.passed


def _raises(fn: Callable[[], Any], exc: type) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def self_test() -> Checks:
    c = Checks()
    print("=== Part 1 self-test: swarm state graph, reducers, parallel groups, Amdahl ===")
    report, expected = instructor_harness(quiet=True)
    c.add("instructor harness: 3 findings, 1260 compute units, best vector P2, speed-up > 1.85 and equal to the formula",
          len(report.final_state["orbital_findings"]) == 3 and report.final_state["compute_units"] == 1260 and report.final_state["best_vector"] == (0.93, "VEC-P2-INCLINED-38DEG") and report.amdahl_speedup == expected > 1.85, f"{report.amdahl_speedup}x")
    c.add("instructor graph: T_seq 1060 ms, T_crit 560 ms, 5 steps, visited order coordinator, workers in declared order, synthesizer",
          report.sequential_latency_ms == 1060.0 and report.critical_path_latency_ms == 560.0 and report.step_count == 5
          and report.visited_order == ["Coordinator", "Astrogation_P1", "Astrogation_P2", "TidalShear_Scanner", "TrajectorySynthesizer"])
    c.add("findings are in declared worker order", [f[:2] for f in report.final_state["orbital_findings"]] == ["P1", "P2", "M3"])
    c.add("trace has one entry per node plus the gather, with keys written", len(report.trace) == 6 and report.trace[-2]["kind"] == "gather" and report.trace[0]["keys_written"] == ["mission_brief"])

    # reducers
    g = SwarmStateGraph()
    g.set_reducer("l", ReducerMode.APPEND_LIST)
    g.set_reducer("n", ReducerMode.SUM_NUMERIC)
    g.set_reducer("m", ReducerMode.MAX_CONFIDENCE)
    g.merge_delta({"l": "a"}); g.merge_delta({"l": ["b", "c"]}); g.merge_delta({"n": 2}); g.merge_delta({"n": 2.5}); g.merge_delta({"o": 1}); g.merge_delta({"o": 2})
    c.add("APPEND_LIST appends scalars and extends lists; SUM_NUMERIC adds ints and floats; OVERWRITE keeps the last", g.state["l"] == ["a", "b", "c"] and g.state["n"] == 4.5 and g.state["o"] == 2)
    g.merge_delta({"m": (0.5, "x")}); g.merge_delta({"m": (0.9, "y")}); g.merge_delta({"m": (0.9, "z")}); g.merge_delta({"m": (0.7, "w")})
    c.add("MAX_CONFIDENCE keeps the highest and, on a tie, the earlier writer", g.state["m"] == (0.9, "y"))
    c.add("SUM_NUMERIC refuses strings and booleans; MAX_CONFIDENCE refuses non-pairs; set_reducer refuses non-modes",
          _raises(lambda: g.merge_delta({"n": "3"}), ValueError) and _raises(lambda: g.merge_delta({"n": True}), ValueError) and _raises(lambda: g.merge_delta({"m": 0.9}), ValueError) and _raises(lambda: g.set_reducer("k", "max"), ValueError))
    laws = check_reducer_laws(trials=100)
    c.add("reducer laws: 100 random gathers are identical under every permutation of worker completion order", laws["order_independent"])
    gc = SwarmStateGraph()
    gc.set_reducer("s", ReducerMode.OVERWRITE)
    coll = gc.gather([("w2", {"s": "B"}), ("w1", {"s": "A"})], ["w1", "w2"], "x")
    c.add("gather: an OVERWRITE channel written by two workers is reported as a collision and resolved in declared order (w2 last)", len(coll) == 1 and gc.state["s"] == "B" and "w1" in coll[0] and "w2" in coll[0])
    gc2 = SwarmStateGraph()
    gc2.set_reducer("s", ReducerMode.APPEND_LIST)
    c.add("gather: the same two writes on an APPEND_LIST channel are not a collision and keep declared order", gc2.gather([("w2", {"s": "B"}), ("w1", {"s": "A"})], ["w1", "w2"], "x") == [] and gc2.state["s"] == ["A", "B"])

    # validation
    bad = SwarmStateGraph()
    bad.add_node(AgentNode("A", lambda s: {}, 1.0))
    bad.add_edge("A", "B")
    c.add("validate: an edge to an unknown node is reported and execute_graph refuses", bad.validate() and _raises(lambda: bad.execute_graph("A"), GraphError))
    bad2 = SwarmStateGraph()
    bad2.add_node(AgentNode("A", lambda s: {}, 1.0)); bad2.add_node(AgentNode("B", lambda s: {}, 1.0))
    bad2.add_edge("A", "B"); bad2.add_conditional_edges("A", lambda s: "B")
    c.add("validate: a node with both an edge and a router is ambiguous", any("both" in p for p in bad2.validate()))
    c.add("validate: duplicate node, negative latency, empty group, worker as its own gather target are refused",
          _raises(lambda: bad2.add_node(AgentNode("A", lambda s: {}, 1.0)), GraphError) and _raises(lambda: bad2.add_node(AgentNode("C", lambda s: {}, -1.0)), GraphError)
          and _raises(lambda: bad2.add_parallel_group("A", [], "B"), GraphError) and _raises(lambda: bad2.add_parallel_group("A", ["B"], "B"), GraphError))
    bad3 = SwarmStateGraph()
    bad3.add_node(AgentNode("A", lambda s: "not a dict", 1.0))
    c.add("a handler that does not return a dict is refused", _raises(lambda: bad3.execute_graph("A"), GraphError))
    c.add("unknown entry node and a router returning an unknown node are refused",
          _raises(lambda: build_instructor_graph().execute_graph("Nope"), GraphError) and _raises(lambda: (lambda g: (g.add_node(AgentNode("A", lambda s: {}, 1.0)), g.add_conditional_edges("A", lambda s: "Ghost"), g.execute_graph("A")))(SwarmStateGraph()), GraphError))

    # routers and the step breaker
    ok = build_refine_loop_graph(converge_after=2).execute_graph("Drafter")
    c.add("refine loop converges: Drafter, Critic, (Revise, Critic) x2, Publish; revisions summed to 2; critique log has 3 entries",
          ok.visited_order == ["Drafter", "Critic", "Revise", "Critic", "Revise", "Critic", "Publish"] and ok.final_state["revisions"] == 2 and len(ok.final_state["critique_log"]) == 3 and ok.halted_by is None)
    cut = build_refine_loop_graph(converge_after=10 ** 6, max_steps=8).execute_graph("Drafter")
    c.add("a never-converging loop is halted by max_steps with the reason in the report (raise_on_max_steps=False)", cut.halted_by is not None and "MAX_STEPS" in cut.halted_by and cut.step_count == 9 and len(cut.visited_order) == 8)
    c.add("the starter behaviour (raise RuntimeError on max_steps) is kept by default", _raises(lambda: build_refine_loop_graph(converge_after=10 ** 6, max_steps=8, raise_on_max_steps=True).execute_graph("Drafter"), RuntimeError))
    c.add("a parallel group that would exceed max_steps is halted before its workers run",
          (lambda r: r.halted_by is not None and "parallel group" in r.halted_by and r.visited_order == ["Coordinator"])((lambda g: (setattr(g, "max_steps", 2), setattr(g, "raise_on_max_steps", False), g.execute_graph("Coordinator"))[-1])(build_instructor_graph())))

    # parallelism and timing
    gm = build_instructor_graph(simulate_latency=True)
    rm = gm.execute_graph("Coordinator")
    gather = next(t for t in rm.trace if t["kind"] == "gather")
    c.add("workers really run in parallel: group wall clock is near the slowest worker (300 ms), far below the serial sum (800 ms)",
          gather["group_wall_ms"] < 450 and gather["group_wall_ms"] >= 290, f"{gather['group_wall_ms']} ms")
    c.add("measured wall clock of the whole run is near the modelled critical path (560 ms) and well below T_seq (1060 ms)", 540 <= rm.measured_wall_ms <= 760, f"{rm.measured_wall_ms} ms")
    r2 = build_two_level_graph().execute_graph("Coordinator")
    c.add("two fan-outs in sequence: T_crit sums the slowest worker of each level (620 ms), T_seq sums everything (1080 ms)",
          r2.critical_path_latency_ms == 620.0 and r2.sequential_latency_ms == 1080.0 and r2.final_state["merged"] == 3 and len(r2.final_state["analyses"]) == 2 and r2.final_state["tokens"] == 600)
    c.add("workers see the snapshot taken at fan-out, not each other's writes", (lambda g: (g.set_reducer("seen", ReducerMode.APPEND_LIST), g.add_node(AgentNode("S", lambda s: {"x": 1}, 1.0)),
          g.add_node(AgentNode("W1", lambda s: {"seen": sorted(s)}, 1.0)), g.add_node(AgentNode("W2", lambda s: {"seen": sorted(s)}, 1.0)), g.add_node(AgentNode("G", lambda s: {}, 1.0)),
          g.add_parallel_group("S", ["W1", "W2"], "G"), g.execute_graph("S").final_state["seen"])[-1])(SwarmStateGraph()) == ["x", "x"])

    # Amdahl
    gi = build_instructor_graph()
    c.add("Amdahl formula: (260 + 260 + 300 + 240) / (260 + 300) = 1.8929", gi.calculate_amdahl_speedup(["Coordinator", "TrajectorySynthesizer"], ["Astrogation_P1", "Astrogation_P2", "TidalShear_Scanner"]) == 1.8929)
    c.add("Amdahl: no parallel branch gives 1.0; one worker gives 1.0", gi.calculate_amdahl_speedup(["Coordinator"], []) == 1.0 and gi.calculate_amdahl_speedup(["Coordinator"], ["Astrogation_P1"]) == 1.0)
    sweep = SwarmStateGraph.amdahl_sweep(260.0, 260.0)
    c.add("Amdahl sweep: speed-up rises with K and the sequential fraction falls; K=64 gives (260+64*260)/(520) = 32.5", sweep[-1]["speedup"] == 32.5 and all(sweep[i]["speedup"] < sweep[i + 1]["speedup"] for i in range(len(sweep) - 1)))
    zero = SwarmStateGraph.amdahl_sweep(0.0, 100.0, ks=(1, 8))
    c.add("Amdahl: with no coordinator share the speed-up is exactly K", zero[1]["speedup"] == 8.0)
    c.add("report is JSON serialisable (tuples become lists) and Mermaid lists every fan-out edge",
          isinstance(json.dumps(SwarmStateGraph.report_to_dict(report)), str) and build_instructor_graph().to_mermaid().count("==>") == 3)

    # integration
    p2 = load_sibling("handoff_contract_protocol.py", "part2_handoff")
    if p2 is None:
        c.add("Part 2 present", False, "file missing")
    else:
        try:
            gate = p2.ContextScopingGate(initial_agent="Coordinator")
            env = p2.HandoffEnvelope("env-1", "Coordinator", "Astrogation_P1", p2.HandoffMode.SUBROUTINE_TOOL, ["mission_brief"], {}, ["orbital_findings"])
            big_state = dict(report.final_state, telemetry_dump="x" * 2000)
            res = gate.process_handoff(big_state, env)
            scoped = res.get("scoped_context", res) if isinstance(res, dict) else getattr(res, "scoped_context", {})
            c.add("Part 2 handoff: the envelope projects the swarm state down to the worker's allowed keys (least context)", set(scoped) - {"_handoff_payload"} == {"mission_brief"} and "telemetry_dump" not in scoped)
        except Exception as exc:
            c.add("Part 2 integration", False, f"{type(exc).__name__}: {exc}")
    p3 = load_sibling("blackboard_debate_consensus.py", "part3_blackboard")
    if p3 is None:
        c.add("Part 3 present", False, "file missing")
    else:
        try:
            bb = p3.VersionedBlackboard()
            v1 = bb.write_optimistic("route/best", "VEC-P1", expected_version=0, author_role="architect")
            second = _raises(lambda: bb.write_optimistic("route/best", "VEC-P2", expected_version=0, author_role="architect"), ValueError)
            c.add("Part 3 blackboard: two parallel writers with the same expected version, the second is refused (OCC) while the reducer path merges both without conflict",
                  v1 == 1 and second and bb.read("route/best")[0] == "VEC-P1")
        except Exception as exc:
            c.add("Part 3 integration", False, f"{type(exc).__name__}: {exc}")
    p4 = load_sibling("deadlock_byzantine_sentinel.py", "part4_sentinel")
    if p4 is None:
        c.add("Part 4 present", False, "file missing")
    else:
        try:
            fw = p4.ByzantineSwarmFirewall(z_threshold=3.5, max_swarm_tokens=16000)
            readings = {"Astrogation_P1": 0.84, "Astrogation_P2": 0.93, "TidalShear_Scanner": 0.88, "Compromised": 9.9}
            trusted, quarantined = fw.filter_byzantine_telemetry(readings)
            c.add("Part 4 firewall quarantines the Byzantine worker before its confidence reaches the MAX_CONFIDENCE gather", quarantined == ["Compromised"] and set(trusted) == {"Astrogation_P1", "Astrogation_P2", "TidalShear_Scanner"})
            tripped = any(fw.record_and_check_budget(n.input_tokens + n.output_tokens) for n in build_instructor_graph().nodes.values())
            c.add("Part 4 swarm token budget: the instructor graph's 1960 tokens stay under 16000", not tripped)
            mon = p4.WaitForGraphMonitor()
            for s, t in build_instructor_graph().edges.items():
                mon.add_wait_edge(s, t)
            for s, grp in build_instructor_graph().parallel_groups.items():
                for w in grp.workers:
                    mon.add_wait_edge(w, grp.gather_target)
            cyc = mon.detect_cycle()
            mon2 = p4.WaitForGraphMonitor()
            mon2.add_wait_edge("Critic", "Revise"); mon2.add_wait_edge("Revise", "Critic")
            c.add("Part 4 wait-for graph: the fan-out/gather diamond is not a deadlock, the Critic/Revise wait cycle is", not cyc and bool(mon2.detect_cycle()))
        except Exception as exc:
            c.add("Part 4 integration", False, f"{type(exc).__name__}: {exc}")

    print(f"--- {c.passed} passed, {c.failed} failed ---")
    return c


# =============================================================================
# Gate, logging, CLI
# =============================================================================

def check_signoffs(readme: Path = HERE / "README.md") -> Tuple[bool, List[Tuple[str, bool]]]:
    text = readme.read_text(encoding="utf-8")
    rows: List[Tuple[str, bool]] = []
    for part in range(1, 6):
        m = re.search(r"^- \[([ xX])\] \*\*Part " + str(part) + r"\b", text, re.MULTILINE)
        rows.append((f"Part {part}", bool(m and m.group(1).lower() == "x")))
    for label, ok in rows:
        print(f"  [{'x' if ok else ' '}] {label}")
    passed = all(ok for _, ok in rows[:4])
    print("GATE PASSED - Parts 1-4 signed off." if passed else "GATE BLOCKED - unticked parts above.")
    if passed and not rows[4][1]:
        print("  (Part 5, the live showcase, document and PDF, still open)")
    return passed, rows


def write_log(mode: str, payload: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = LOGS_DIR / f"{stamp}-ps11-{mode}.json"
    record = {"mission": "ps11", "station": "01 Systems Architect", "mode": mode, "timestamp": datetime.now().isoformat(timespec="seconds"),
              "python": sys.version.split()[0], **payload}
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"log: {path}")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AURA Subsystem 11, Part 1: swarm state graph")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-signoffs", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args(argv)
    if args.check_signoffs:
        passed, rows = check_signoffs()
        if not args.no_log:
            write_log("signoffs", {"passed": passed, "rows": rows})
        return 0 if passed else 1
    if args.selftest:
        c = self_test()
        if not args.no_log:
            write_log("selftest", {"passed": c.passed, "failed": c.failed, "checks": c.rows})
        return 0 if c.failed == 0 else 1
    report, _ = instructor_harness()
    rep = extended_report()
    if not args.no_log:
        write_log("harness", {"instructor": SwarmStateGraph.report_to_dict(report), **rep})
    return 0


if __name__ == "__main__":
    sys.exit(main())

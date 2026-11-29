"""
USSE Noosphere — Mission 11 (SEC-11-M31: Andromeda Galaxy Core)
Station Role 4: Security & Ethics Sentinel
Deliverable: deadlock_byzantine_sentinel.py
Officer: Janusz Manczak
"""

from dataclasses import dataclass
import math
import statistics
from typing import Dict, List, Optional, Tuple


WHITE = 0  # Unvisited vertex
GRAY = 1   # Active on current DFS recursion stack (ancestor)
BLACK = 2  # Fully explored subtree (safe cross/forward edge target)


@dataclass
class WaitEdge:
    waiter: str
    holder: str
    priority: int = 5  # Lower integer = lower priority (pre-empted first on deadlock)


@dataclass
class DeadlockResolution:
    detected_cycle: List[str]
    preempted_edge: Optional[WaitEdge]
    post_resolution_cycle: List[str]


class WaitForGraphMonitor:
    """
    O(|V| + |E|) 3-Color Depth-First Search Wait-For Digraph Cycle Detector.
    Distinguishes true Coffman circular wait deadlocks (GRAY back-edges)
    from benign convergent diamond DAG merges (BLACK cross/forward edges).
    """

    def __init__(self):
        self.adj: Dict[str, List[WaitEdge]] = {}

    def add_wait_edge(self, u: str, v: str, priority: int = 5) -> None:
        self.adj.setdefault(u, []).append(WaitEdge(waiter=u, holder=v, priority=priority))
        self.adj.setdefault(v, [])

    def remove_wait_edge(self, u: str, v: str) -> None:
        if u in self.adj:
            self.adj[u] = [edge for edge in self.adj[u] if edge.holder != v]

    def detect_cycle(self) -> List[str]:
        """
        Executes 3-Color DFS across all vertices.
        Returns minimal closed cycle path [v, ..., u, v] if a cycle exists, else [].
        """
        color: Dict[str, int] = {node: WHITE for node in self.adj}
        stack: List[str] = []
        pos_in_stack: Dict[str, int] = {}

        def dfs(u: str) -> Optional[List[str]]:
            color[u] = GRAY
            pos_in_stack[u] = len(stack)
            stack.append(u)

            for edge in self.adj.get(u, []):
                v = edge.holder
                v_color = color.get(v, WHITE)
                if v_color == GRAY:
                    # Back-edge to active ancestor v -> extract exact minimal cycle!
                    cycle_start = pos_in_stack[v]
                    return stack[cycle_start:] + [v]
                if v_color == WHITE:
                    found = dfs(v)
                    if found is not None:
                        return found
                # If v_color == BLACK: convergent DAG cross/forward edge (safe!)

            stack.pop()
            pos_in_stack.pop(u, None)
            color[u] = BLACK
            return None

        for vertex in sorted(self.adj.keys()):
            if color[vertex] == WHITE:
                cycle = dfs(vertex)
                if cycle is not None:
                    return cycle
        return []


class SupervisorDeadlockArbiter:
    """
    Breaks Coffman circular wait deadlocks deterministically by pre-empting the
    lowest-priority waiting edge along the minimal cycle (with lexicographic tie-break).
    """

    @staticmethod
    def resolve_deadlock(monitor: WaitForGraphMonitor) -> DeadlockResolution:
        cycle = monitor.detect_cycle()
        if not cycle:
            return DeadlockResolution(
                detected_cycle=[], preempted_edge=None, post_resolution_cycle=[]
            )

        cycle_edges: List[WaitEdge] = []
        for idx in range(len(cycle) - 1):
            u, v = cycle[idx], cycle[idx + 1]
            for edge in monitor.adj.get(u, []):
                if edge.holder == v:
                    cycle_edges.append(edge)
                    break

        victim = min(cycle_edges, key=lambda e: (e.priority, e.waiter, e.holder))
        monitor.remove_wait_edge(victim.waiter, victim.holder)
        remaining = monitor.detect_cycle()

        return DeadlockResolution(
            detected_cycle=cycle,
            preempted_edge=victim,
            post_resolution_cycle=remaining,
        )


class ByzantineSwarmFirewall:
    """
    Protects swarm aggregation against compromised/hallucinating worker telemetry
    via robust Median Absolute Deviation (MAD) z-scores and enforces a swarm-wide
    token budget circuit breaker.
    """

    def __init__(self, z_threshold: float = 3.5, max_swarm_tokens: int = 16000):
        self.z_threshold = z_threshold
        self.max_swarm_tokens = max_swarm_tokens
        self.cumulative_tokens = 0

    def check_z_score(self, telemetry_val: float, median: float, mad: float) -> bool:
        """
        Computes modified z-score z_MAD = 0.6745 * |x - median| / MAD.
        Returns True (quarantine!) if z_MAD > z_threshold or non-finite.
        """
        if not math.isfinite(telemetry_val):
            return True
        effective_mad = max(mad, 1e-6)
        modified_z = 0.6745 * abs(telemetry_val - median) / effective_mad
        return modified_z > self.z_threshold

    def filter_byzantine_telemetry(
        self, readings: Dict[str, float]
    ) -> Tuple[Dict[str, float], List[str]]:
        if not readings:
            return {}, []

        finite_values = [v for v in readings.values() if math.isfinite(v)]
        if not finite_values:
            return {}, list(readings.keys())

        med = statistics.median(finite_values)
        mad = statistics.median([abs(v - med) for v in finite_values])

        trusted: Dict[str, float] = {}
        quarantined: List[str] = []
        for agent_id, val in readings.items():
            if self.check_z_score(val, med, mad):
                quarantined.append(agent_id)
            else:
                trusted[agent_id] = val
        return trusted, quarantined

    def record_and_check_budget(self, step_tokens: int) -> bool:
        """Returns True if swarm token circuit breaker trips (> max_swarm_tokens)."""
        if step_tokens < 0:
            raise ValueError(f"step_tokens must be non-negative, got {step_tokens}")
        self.cumulative_tokens += step_tokens
        return self.cumulative_tokens > self.max_swarm_tokens


# --- Extra Verification Suite (Janusz Manczak) --------------------------------

def run_tests() -> int:
    """Run 12 assertions covering 3-Color DFS cycles, deadlock resolution, MAD firewall, and token budget."""
    tests = []

    # 1. Convergent Diamond DAG yields zero false positives
    d = WaitForGraphMonitor()
    d.add_wait_edge("Root", "BranchA")
    d.add_wait_edge("Root", "BranchB")
    d.add_wait_edge("BranchA", "MergeSink")
    d.add_wait_edge("BranchB", "MergeSink")
    tests.append(("Diamond DAG (BLACK cross-edge) yields empty cycle", d.detect_cycle() == []))

    # 2. Ship Anomaly 11 circular wait extracts exact 4-element minimal cycle and preempts lowest priority
    a11 = WaitForGraphMonitor()
    a11.add_wait_edge("Astrogation", "ProtocolValidator", priority=9)
    a11.add_wait_edge("ProtocolValidator", "PayloadBuilder", priority=7)
    a11.add_wait_edge("PayloadBuilder", "Astrogation", priority=2)
    res2 = SupervisorDeadlockArbiter.resolve_deadlock(a11)
    tests.append((
        "Ship Anomaly 11 cycle extracted and broken at lowest-priority edge (PayloadBuilder -> Astrogation)",
        res2.detected_cycle == ["Astrogation", "ProtocolValidator", "PayloadBuilder", "Astrogation"]
        and res2.preempted_edge is not None
        and res2.preempted_edge.waiter == "PayloadBuilder"
        and res2.post_resolution_cycle == [],
    ))

    # 3. Stem leading into cycle extracts minimal cycle without the stem node
    stem = WaitForGraphMonitor()
    stem.add_wait_edge("0_Entry", "A", priority=1)
    stem.add_wait_edge("A", "B", priority=5)
    stem.add_wait_edge("B", "C", priority=5)
    stem.add_wait_edge("C", "A", priority=5)
    cyc3 = stem.detect_cycle()
    tests.append((
        "Stem leading into cycle extracts minimal loop [A, B, C, A] excluding stem",
        cyc3 == ["A", "B", "C", "A"],
    ))

    # 4. Self-loop detected and cleared cleanly
    sl = WaitForGraphMonitor()
    sl.add_wait_edge("SelfWaiter", "SelfWaiter", priority=4)
    res4 = SupervisorDeadlockArbiter.resolve_deadlock(sl)
    tests.append((
        "Self-loop [SelfWaiter, SelfWaiter] detected and cleared",
        res4.detected_cycle == ["SelfWaiter", "SelfWaiter"] and res4.post_resolution_cycle == [],
    ))

    # 5. Acyclic graph resolve_deadlock returns no-op resolution
    acyclic = WaitForGraphMonitor()
    acyclic.add_wait_edge("Alpha", "Beta")
    res5 = SupervisorDeadlockArbiter.resolve_deadlock(acyclic)
    tests.append((
        "Acyclic graph returns empty detected_cycle and preempted_edge=None",
        res5.detected_cycle == [] and res5.preempted_edge is None and res5.post_resolution_cycle == [],
    ))

    # 6. Lexicographic tie-breaking when cycle edges share lowest priority
    tie = WaitForGraphMonitor()
    tie.add_wait_edge("Beta", "Alpha", priority=3)
    tie.add_wait_edge("Alpha", "Gamma", priority=3)
    tie.add_wait_edge("Gamma", "Beta", priority=8)
    res6 = SupervisorDeadlockArbiter.resolve_deadlock(tie)
    tests.append((
        "Lexicographic tie-breaker selects (Alpha -> Gamma) when priorities tie at 3",
        res6.preempted_edge is not None and res6.preempted_edge.waiter == "Alpha" and res6.post_resolution_cycle == [],
    ))

    # 7. Disjoint cycles: first resolution leaves second cycle, second resolution clears graph
    disj = WaitForGraphMonitor()
    disj.add_wait_edge("A1", "A2", priority=1)
    disj.add_wait_edge("A2", "A1", priority=5)
    disj.add_wait_edge("B1", "B2", priority=2)
    disj.add_wait_edge("B2", "B1", priority=6)
    r7a = SupervisorDeadlockArbiter.resolve_deadlock(disj)
    r7b = SupervisorDeadlockArbiter.resolve_deadlock(disj)
    tests.append((
        "Disjoint cycles resolved sequentially until post_resolution_cycle == []",
        r7a.post_resolution_cycle != [] and r7b.post_resolution_cycle == [],
    ))

    # 8. Byzantine MAD firewall quarantines rogue outlier while keeping honest cluster
    fw8 = ByzantineSwarmFirewall(z_threshold=3.5, max_swarm_tokens=10000)
    clean8, quar8 = fw8.filter_byzantine_telemetry({
        "Probe_1": -301.2, "Probe_2": -300.8, "Probe_3": -301.5, "Probe_4": -300.9, "Rogue": 999.0
    })
    tests.append((
        "Byzantine MAD z-score quarantines Rogue=999.0 while retaining 4 honest probes",
        quar8 == ["Rogue"] and len(clean8) == 4,
    ))

    # 9. Empty telemetry dict handled gracefully
    clean9, quar9 = fw8.filter_byzantine_telemetry({})
    tests.append(("Empty telemetry readings handled gracefully ({}, [])", clean9 == {} and quar9 == []))

    # 10. Non-finite (NaN / inf) readings quarantined without poisoning median/MAD
    clean10, quar10 = fw8.filter_byzantine_telemetry({
        "P1": 10.0, "P2": 10.2, "P3": 10.1, "BadNaN": float("nan"), "BadInf": float("inf")
    })
    tests.append((
        "NaN and Inf telemetry quarantined without corrupting finite cluster",
        set(quar10) == {"BadNaN", "BadInf"} and set(clean10.keys()) == {"P1", "P2", "P3"},
    ))

    # 11. Zero-MAD cluster accepts identical readings and quarantines small tamper
    clean11, quar11 = fw8.filter_byzantine_telemetry({"A": 5.0, "B": 5.0, "C": 5.0, "D": 5.0, "Spoof": 5.05})
    tests.append((
        "Zero-MAD consensus keeps identical probes and quarantines Spoof=5.05",
        quar11 == ["Spoof"] and len(clean11) == 4,
    ))

    # 12. Swarm token circuit breaker exact boundary & negative validation
    fw12 = ByzantineSwarmFirewall(max_swarm_tokens=10000)
    b_exact = fw12.record_and_check_budget(10000)
    b_over = fw12.record_and_check_budget(1)
    try:
        fw12.record_and_check_budget(-5)
        neg_rejected = False
    except ValueError:
        neg_rejected = True
    tests.append((
        "Token circuit breaker trips strictly > max_swarm_tokens and rejects negative tokens",
        b_exact is False and b_over is True and neg_rejected,
    ))

    print("\n--- Deadlock & Byzantine Sentinel Verification Suite (Janusz Manczak) ---")
    for name, ok in tests:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    failed = sum(not ok for _, ok in tests)
    print(f"--- {len(tests) - failed} passed, {failed} failed ---")
    return failed


if __name__ == "__main__":
    # 1. Verify Diamond DAG produces ZERO false-positive cycle alerts
    diamond = WaitForGraphMonitor()
    diamond.add_wait_edge("Root", "BranchA")
    diamond.add_wait_edge("Root", "BranchB")
    diamond.add_wait_edge("BranchA", "MergeSink")
    diamond.add_wait_edge("BranchB", "MergeSink")
    assert diamond.detect_cycle() == []
    print("[Diamond DAG Check] BLACK cross-edge accepted with 0 false positives.")

    # 2. Verify Ship Anomaly 11 Circular Wait Detection & Deterministic Pre-Emption
    anomaly11 = WaitForGraphMonitor()
    anomaly11.add_wait_edge("Astrogation", "ProtocolValidator", priority=9)
    anomaly11.add_wait_edge("ProtocolValidator", "PayloadBuilder", priority=7)
    anomaly11.add_wait_edge("PayloadBuilder", "Astrogation", priority=2)  # Lowest priority

    resolution = SupervisorDeadlockArbiter.resolve_deadlock(anomaly11)
    print(
        f"[Ship Anomaly 11 Resolved] cycle={resolution.detected_cycle} | "
        f"preempted=({resolution.preempted_edge.waiter} -> {resolution.preempted_edge.holder}) | "
        f"post_cycle={resolution.post_resolution_cycle}"
    )
    assert len(resolution.detected_cycle) == 4
    assert resolution.preempted_edge is not None
    assert resolution.preempted_edge.waiter == "PayloadBuilder"
    assert resolution.post_resolution_cycle == []

    # 3. Verify Byzantine MAD Outlier Quarantine & Swarm Token Circuit Breaker
    firewall = ByzantineSwarmFirewall(z_threshold=3.5, max_swarm_tokens=10000)
    sensor_reports = {
        "Probe_Alpha": -301.2,
        "Probe_Beta": -300.8,
        "Probe_Gamma": -301.5,
        "Probe_Delta": -300.9,
        "Rogue_Spoofer": 999.0,
    }
    clean, quarantined = firewall.filter_byzantine_telemetry(sensor_reports)
    print(f"[Byzantine Firewall] clean={list(clean.keys())} | quarantined={quarantined}")
    assert quarantined == ["Rogue_Spoofer"] and "Rogue_Spoofer" not in clean
    assert firewall.record_and_check_budget(6000) is False
    assert firewall.record_and_check_budget(5500) is True
    print("[PASS] Part 4 Security: 3-Color DFS Deadlock Arbiter & Byzantine Firewall Confirmed.")

    if run_tests():
        raise SystemExit(1)

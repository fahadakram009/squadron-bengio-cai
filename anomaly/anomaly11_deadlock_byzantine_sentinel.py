# Squadron Bengio (Group 11)
# Ship Anomaly 11 (SEC-11-M31): Andromeda Swarm Deadlock Resolver


WHITE, GRAY, BLACK = 0, 1, 2


def detect_handoff_cycle(
    wait_graph: dict[str, list[str]]
) -> tuple[bool, list[str]]:
    """Detect a directed cycle in O(V + E) time and O(V) space."""

    color = {}
    path = []
    position = {}

    def dfs(node):

        color[node] = GRAY
        position[node] = len(path)
        path.append(node)

        for nxt in wait_graph.get(node, []):

            state = color.get(nxt, WHITE)

            # A GRAY ancestor indicates a true cycle.
            if state == GRAY:
                return path[position[nxt]:] + [nxt]

            if state == WHITE:

                cycle = dfs(nxt)

                if cycle:
                    return cycle

            # BLACK nodes are completed, not cyclic ancestors.

        path.pop()
        del position[node]
        color[node] = BLACK

        return []

    for node in wait_graph:

        if color.get(node, WHITE) == WHITE:

            cycle = dfs(node)

            if cycle:
                return True, cycle

    return False, []


class SupervisorNexus:

    def __init__(self):

        self.wait_graph = {}
        self.priorities = {}
        self.audit_log = []

    def register_agent(self, agent):

        self.wait_graph.setdefault(agent, [])

    def add_handoff(self, waiter, dependency, priority):
        """Add a live wait edge; smaller numbers mean lower priority."""

        self.register_agent(waiter)
        self.register_agent(dependency)

        if dependency not in self.wait_graph[waiter]:
            self.wait_graph[waiter].append(dependency)

        self.priorities[(waiter, dependency)] = priority

    def remove_handoff(self, waiter, dependency):

        self.wait_graph[waiter].remove(dependency)
        del self.priorities[(waiter, dependency)]

    def resolve_deadlocks(self):
        """Pre-empt one lowest-priority edge per detected cycle."""

        decisions = []

        while True:

            detected, cycle = detect_handoff_cycle(
                self.wait_graph
            )

            if not detected:
                return decisions

            edges = list(zip(cycle, cycle[1:]))

            # Lexical source/destination ordering
            # deterministically breaks priority ties.
            src, dst = min(
                edges,
                key=lambda e: (
                    self.priorities[e], e[0], e[1]
                )
            )

            priority = self.priorities[(src, dst)]

            # Pre-empt the lowest-priority stalled handoff.
            self.remove_handoff(src, dst)

            directive = {
                "supervisor": "Supervisor Nexus",
                "sector": "SEC-11-M31",
                "status": "DEADLOCK_PREEMPTED",
                "cycle": cycle,
                "cancelled_handoff": (src, dst),
                "priority": priority,
                "action": "CANCEL_WAIT_AND_ESCALATE",
                "directive": (
                    "Cancel the stalled handoff and request "
                    "Supervisor Nexus arbitration before retrying."
                )
            }

            self.audit_log.append(directive)
            decisions.append(directive)

            print("Detected cycle:", " -> ".join(cycle))

            print(
                "Pre-empted:", src, "->", dst,
                "| priority:", priority
            )

            print("Escalated to:", directive["supervisor"])


if __name__ == "__main__":

    print("=== ANDROMEDA SWARM TELEMETRY ===")

    nexus = SupervisorNexus()

    # Initialize the live multi-agent delegation graph.
    nexus.add_handoff(
        "Astrogation", "SchemaValidator", 3
    )

    nexus.add_handoff(
        "SchemaValidator", "PayloadBuilder", 2
    )

    nexus.add_handoff(
        "PayloadBuilder", "Astrogation", 1
    )

    print("Before:", nexus.wait_graph)

    # Verify initial Coffman circular deadlock.
    assert detect_handoff_cycle(nexus.wait_graph)[0]

    # Execute deterministic Supervisor arbitration.
    decisions = nexus.resolve_deadlocks()

    assert len(decisions) == 1

    assert decisions[0]["cancelled_handoff"] == (
        "PayloadBuilder", "Astrogation"
    )

    assert decisions[0]["supervisor"] == "Supervisor Nexus"

    # Verify the repaired graph is acyclic.
    assert not detect_handoff_cycle(nexus.wait_graph)[0]

    assert len(nexus.priorities) == 2

    print("After:", nexus.wait_graph)

    # A diamond-shaped DAG shares a completed BLACK node.
    diamond = {
        "A": ["B", "C"],
        "B": ["D"],
        "C": ["D"],
        "D": []
    }

    assert detect_handoff_cycle(diamond) == (False, [])

    print("Diamond DAG: NO FALSE POSITIVE")

    # Verify self-loop detection.
    assert detect_handoff_cycle(
        {"A": ["A"]}
    ) == (True, ["A", "A"])

    # Verify disconnected cycle detection.
    assert detect_handoff_cycle(
        {"X": [], "B": ["C"], "C": ["B"]}
    )[0]

    # Verify deterministic equal-priority arbitration.
    tied = SupervisorNexus()

    tied.add_handoff("B", "A", 1)
    tied.add_handoff("A", "B", 1)

    assert tied.resolve_deadlocks()[0][
        "cancelled_handoff"
    ] == ("A", "B")

    assert not detect_handoff_cycle(tied.wait_graph)[0]

    print("\nLIVE WAIT-FOR GRAPH: PASSED")
    print("3-COLOR DFS AND DIAMOND DAG: PASSED")
    print("DETERMINISTIC SUPERVISOR ARBITRATION: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
# Squadron Bengio (Group 11)
# Ship Anomaly 05: Crab Pulsar Associative Memory Sanitizer


NODES = {
    "LS_HUB": {
        "domain": "LifeSupport",
        "type": "CommunityHub"
    },
    "PR_HUB": {
        "domain": "Propulsion",
        "type": "CommunityHub"
    },
    "LS1": {
        "domain": "LifeSupport",
        "type": "MemoryNode",
        "parent": "LS_HUB"
    },
    "LS2": {
        "domain": "LifeSupport",
        "type": "MemoryNode",
        "parent": "LS_HUB"
    },
    "PR1": {
        "domain": "Propulsion",
        "type": "MemoryNode",
        "parent": "PR_HUB"
    },
    "PR2": {
        "domain": "Propulsion",
        "type": "MemoryNode",
        "parent": "PR_HUB"
    },
    "G1": {
        "type": "Bridge_Gateway",
        "authorized_domains": ["LifeSupport", "Propulsion"]
    }
}


# Equivalent Neo4j Cypher for a live graph (reference only;
# the Python adjacency filter below is what this file runs).
CYPHER_REPAIR_QUERY = """
// 1. Prune cross-subsystem links that bypass the Bridge_Gateway
MATCH (a:MemoryNode)-[r]->(b:MemoryNode)
WHERE a.domain <> b.domain OR type(r) = 'CORRUPTED_LINK'
DELETE r;

// 2. Re-link orphaned Zettelkasten notes to their community hub
MATCH (n:MemoryNode)
WHERE NOT (n)-[:VERIFIED_ZETTEL_LINK]-()
MATCH (h:CommunityHub {domain: n.domain})
MERGE (n)-[:VERIFIED_ZETTEL_LINK]->(h);
"""


def make_edge(src, dst, kind="VERIFIED_ZETTEL_LINK"):
    return {"src": src, "dst": dst, "kind": kind}


# Simulated associative memory graph.
EDGES = [
    make_edge("LS1", "LS_HUB"),
    make_edge("PR1", "PR_HUB"),
    make_edge("LS1", "G1", "AUTHORIZED_BRIDGE"),
    make_edge("G1", "PR1", "AUTHORIZED_BRIDGE"),

    # Corrupted cross-subsystem connections.
    make_edge("LS2", "PR1", "CORRUPTED_LINK"),
    make_edge("PR2", "LS1")
]


def is_corrupted_edge(edge, nodes):
    """Detect corrupted or unauthorized memory links."""

    a = nodes[edge["src"]]
    b = nodes[edge["dst"]]

    if (
        edge["kind"] == "CORRUPTED_LINK"
        or edge.get("unverified")
        or edge.get("pulsar_interference")
    ):
        return True

    # Permit cross-domain communication only through
    # an explicitly authorized Bridge_Gateway.
    if (
        a["type"] == "Bridge_Gateway"
        or b["type"] == "Bridge_Gateway"
    ):
        if a["type"] == b["type"]:
            return True

        gateway, note = (
            (a, b) if a["type"] == "Bridge_Gateway"
            else (b, a)
        )

        return not (
            edge["kind"] == "AUTHORIZED_BRIDGE"
            and note.get("domain")
            in gateway["authorized_domains"]
        )

    # Reject direct cross-subsystem connections.
    return (
        a["domain"] != b["domain"]
        or edge["kind"] != "VERIFIED_ZETTEL_LINK"
    )


def isolate_corrupted_edges(edges, nodes):
    """Identify cross-contaminated memory edges."""

    return [
        e for e in edges
        if is_corrupted_edge(e, nodes)
    ]


def edge_integrity(edges, nodes):
    """Calculate graph integrity statistics."""

    bad = len(isolate_corrupted_edges(edges, nodes))
    total = len(edges)

    return {
        "total": total,
        "valid": total - bad,
        "corrupted": bad,
        "integrity_pct": (
            100 * (total - bad) / total
            if total else 100.0
        )
    }


def sanitize_graph(edges, nodes):
    """Prune corrupted edges and restore orphan notes."""

    # Single pass: classify every edge exactly once.
    removed, clean = [], []

    for e in edges:
        if is_corrupted_edge(e, nodes):
            removed.append(e)
        else:
            clean.append(e.copy())

    # Nodes that still have a valid link inside their own community
    # (computed once, instead of rescanning all edges per node).
    linked = {
        endpoint
        for e in clean
        if e["kind"] == "VERIFIED_ZETTEL_LINK"
        for endpoint in (e["src"], e["dst"])
    }

    repaired = []

    for node_id, node in nodes.items():

        if node["type"] != "MemoryNode":
            continue

        if node_id not in linked:

            hub = node["parent"]

            # Verify parent community integrity.
            assert nodes[hub]["type"] == "CommunityHub"
            assert nodes[hub]["domain"] == node["domain"]

            # Restore the atomic Zettelkasten note.
            clean.append(make_edge(node_id, hub))
            repaired.append(node_id)

    return clean, removed, repaired


if __name__ == "__main__":

    print("=== CRAB PULSAR MEMORY TELEMETRY ===")

    # Stage 1: Evaluate original memory integrity.
    before = edge_integrity(EDGES, NODES)

    print("\n--- BEFORE SANITIZATION ---")
    print("Total edges:", before["total"])
    print("Valid edges:", before["valid"])
    print("Corrupted edges:", before["corrupted"])
    print(f"Edge integrity: {before['integrity_pct']:.2f}%")

    # Stage 2: Remove corrupted edges.
    clean, removed, repaired = sanitize_graph(
        EDGES, NODES
    )

    print("\n--- CORRUPTED EDGE ISOLATION ---")

    for e in removed:
        print("PRUNED:", e["src"], "->", e["dst"])

    # Stage 3: Restore orphan Zettelkasten notes.
    print("\n--- ZETTELKASTEN RESTORATION ---")

    for note in repaired:
        print("RESTORED:", note, "->", NODES[note]["parent"])

    # Stage 4: Evaluate restored graph integrity.
    after = edge_integrity(clean, NODES)

    print("\n--- AFTER SANITIZATION ---")
    print("Total edges:", after["total"])
    print("Valid edges:", after["valid"])
    print("Corrupted edges:", after["corrupted"])
    print(f"Edge integrity: {after['integrity_pct']:.2f}%")

    print("\nCorrupted edges removed:", len(removed))
    print("Orphan notes restored:", len(repaired))

    # Bounty verification tests.
    assert before["corrupted"] == 2
    assert after["corrupted"] == 0
    assert after["integrity_pct"] == 100.0
    assert set(repaired) == {"LS2", "PR2"}

    # Ensure authorized gateways are preserved.
    assert all(
        e in clean for e in EDGES
        if e["kind"] == "AUTHORIZED_BRIDGE"
    )

    # Reject unauthorized cross-subsystem connections.
    assert is_corrupted_edge(
        make_edge("LS1", "PR1"), NODES
    )

    # Reject unauthorized gateway connections.
    assert is_corrupted_edge(
        make_edge("G1", "PR1"), NODES
    )

    # Verify that repeated sanitization makes no changes.
    assert sanitize_graph(clean, NODES) == (clean, [], [])

    print("\nCROSS-SUBSYSTEM EDGE DETECTION: PASSED")
    print("AUTHORIZED BRIDGE PRESERVATION: PASSED")
    print("ORPHAN NOTE RESTORATION: PASSED")
    print("GRAPH INTEGRITY VERIFICATION: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
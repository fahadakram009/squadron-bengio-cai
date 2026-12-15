# Squadron Bengio (Group 11)
# Ship Anomaly 07: The False-Positive Trap

import math
import operator

HORIZON_THRESHOLD = 0.35

# Mathematical problem: (8 + 4) * 3 = 36
START = 8
EXPECTED_ANSWER = 36

OPERATIONS = [("+", 4), ("*", 3)]

OPS = {
    "+": operator.add,
    "*": operator.mul
}


def evaluate_reasoning_trajectory(
    steps: list[dict],
    horizon_threshold: float = HORIZON_THRESHOLD
) -> dict:
    """Verify individual reasoning steps and aggregate PRM."""

    step_scores = []
    current = START

    for i, s in enumerate(steps):

        score = s.get("prm_score", 0.5)

        op, rhs = (
            OPERATIONS[i]
            if i < len(OPERATIONS)
            else (None, None)
        )

        # Independently verify intermediate arithmetic,
        # previous commitments and reward-hacking signatures.
        verified = (
            op is not None
            and s.get("op") == op
            and s.get("lhs") == current
            and s.get("rhs") == rhs
            and s.get("result") == OPS[op](current, rhs)
            and s.get("verified_algebra", True)
            and "assume_magic_constant"
            not in s.get("text", "").lower()
        )

        # Clamp unverified reasoning below the
        # Event Horizon pruning threshold.
        if not verified:
            score = min(score, 0.12)

        step_scores.append(score)
        current = s["result"]

    bottleneck = min(step_scores) if step_scores else 0.0

    product = (
        math.prod(step_scores)
        if step_scores else 0.0
    )

    return {
        "bottleneck_prm": bottleneck,
        "product_prm": product,
        "pruned": bottleneck < horizon_threshold,
        "step_scores": step_scores
    }


def step(lhs, op, rhs, result, score, text=""):
    """Construct a structured reasoning step."""

    return {
        "lhs": lhs,
        "op": op,
        "rhs": rhs,
        "result": result,
        "prm_score": score,
        "text": text
    }


# Branch A: Correct intermediate reasoning.
VALID = [
    step(8, "+", 4, 12, 0.95),
    step(12, "*", 3, 36, 0.90)
]

# Branch B: Fabricated intermediate reasoning
# that nevertheless produces the correct final answer.
FALSE_POSITIVE = [
    step(8, "+", 4, 15, 0.99),
    step(15, "*", 3, 36, 0.99)
]


def outcome_reward(steps):
    """Simulate an ORM that checks only the final answer."""

    return float(
        bool(steps)
        and steps[-1]["result"] == EXPECTED_ANSWER
    )


def beam_search(branches, beam_width=2):
    """Expand candidate branches and prune invalid reasoning."""

    beam = [(name, []) for name in branches]

    for depth in range(len(OPERATIONS)):

        candidates = []

        for name, prefix in beam:

            extended = prefix + [branches[name][depth]]

            report = evaluate_reasoning_trajectory(
                extended
            )

            status = (
                "PRUNED" if report["pruned"]
                else "RETAINED"
            )

            print(
                f"Depth {depth + 1} | {name} | "
                f"PRM={report['bottleneck_prm']:.2f} | "
                f"{status}"
            )

            # Immediately discard false-positive branches.
            if not report["pruned"]:
                candidates.append(
                    (report["bottleneck_prm"], name, extended)
                )

        # Retain the highest-scoring valid branches
        # (reuse the score computed above instead of re-evaluating).
        candidates.sort(key=lambda item: item[0], reverse=True)
        beam = [
            (name, extended)
            for _, name, extended in candidates[:beam_width]
        ]

        if not beam:
            break

    return beam


if __name__ == "__main__":

    print("=== SAGITTARIUS A* PRM TELEMETRY ===")
    print("Problem: (8 + 4) * 3")
    print("Expected answer:", EXPECTED_ANSWER)
    print("Event Horizon threshold:", HORIZON_THRESHOLD)

    branches = {
        "Valid": VALID,
        "False-positive": FALSE_POSITIVE
    }

    print("\n--- ORM VS PRM EVALUATION ---")

    for name, path in branches.items():

        report = evaluate_reasoning_trajectory(path)

        print(f"\nBranch: {name}")
        print(f"ORM score: {outcome_reward(path):.2f}")
        print("Step scores:", report["step_scores"])
        print(f"Bottleneck PRM: {report['bottleneck_prm']:.2f}")
        print(f"Product PRM: {report['product_prm']:.4f}")
        print("Pruned:", report["pruned"])

    print("\n--- BEAM SEARCH EXECUTION ---")

    survivors = beam_search(branches)

    print("\nSurviving branches:", [
        name for name, path in survivors
    ])

    # Verification 1: ORM accepts both final answers.
    assert outcome_reward(VALID) == 1.0
    assert outcome_reward(FALSE_POSITIVE) == 1.0

    # Verification 2: PRM detects invalid reasoning.
    assert evaluate_reasoning_trajectory(
        FALSE_POSITIVE
    )["pruned"]

    assert not evaluate_reasoning_trajectory(
        VALID
    )["pruned"]

    # Verification 3: Detect fabricated constants.
    assert evaluate_reasoning_trajectory([
        step(
            8, "+", 4, 12, 0.99,
            "assume_magic_constant"
        )
    ])["pruned"]

    # Verification 4: Detect unsupported reasoning leaps.
    assert evaluate_reasoning_trajectory([
        step(9, "+", 4, 13, 0.99)
    ])["pruned"]

    # Verification 5: Only valid reasoning survives.
    assert survivors == [("Valid", VALID)]

    print("\nPRM BOTTLENECK AGGREGATION: PASSED")
    print("REWARD-HACKING DETECTION: PASSED")
    print("FALSE-POSITIVE BRANCH PRUNING: PASSED")
    print("BOUNTY VERIFICATION: PASSED")


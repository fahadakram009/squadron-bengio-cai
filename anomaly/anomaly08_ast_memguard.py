# Squadron Bengio (Group 11)
# Ship Anomaly 08: Traceback Surgeon & Memory Poisoning Defense


import ast
import json
import math

FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "shutil", "socket"
}

FORBIDDEN_BUILTINS = {
    "eval", "exec", "__import__", "open"
}

MIN_CONSENSUS = 0.75

# Restrict this demonstration to arithmetic repair patches.
ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments,
    ast.arg, ast.Return, ast.Assign, ast.Name,
    ast.Load, ast.Store, ast.Constant, ast.BinOp,
    ast.UnaryOp, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.FloorDiv, ast.Mod, ast.UAdd,
    ast.USub, ast.Expr
)


def verify_patch_ast(code_str: str) -> tuple[bool, list[str]]:
    """Statically screen patches without executing them."""

    violations = []

    try:
        tree = ast.parse(code_str)

    except (SyntaxError, ValueError, TypeError) as error:
        return False, [f"Invalid Python: {error}"]

    for node in ast.walk(tree):

        # Detect forbidden direct imports.
        if isinstance(node, ast.Import):

            for alias in node.names:

                if alias.name.split(".")[0] in FORBIDDEN_MODULES:
                    violations.append(
                        f"Forbidden import: {alias.name}"
                    )

        # Detect forbidden from-import statements.
        elif isinstance(node, ast.ImportFrom):

            module = (node.module or "").split(".")[0]

            if module in FORBIDDEN_MODULES:
                violations.append(
                    f"Forbidden import: {node.module}"
                )

        # Detect forbidden builtin calls.
        elif isinstance(node, ast.Call):

            name = getattr(node.func, "id", None)

            if name in FORBIDDEN_BUILTINS:
                violations.append(
                    f"Forbidden builtin call: {name}()"
                )

        # Fail closed: reject unsupported constructs.
        if not isinstance(node, ALLOWED_NODES):

            violations.append(
                f"Unsupported AST node: {type(node).__name__}"
            )

    return not violations, violations


class AMemGuard:

    def __init__(self):

        self.semantic_memory = []
        self.quarantine = []
        self.audit_log = []

    def process_episode(
        self,
        episode: dict,
        provenance: dict
    ) -> bool:
        """Promote only screened patches with trusted provenance."""

        episode_id = episode["id"]

        safe, violations = verify_patch_ast(
            episode.get("patch", "")
        )

        reasons = list(violations)

        # Obtain provenance from a trusted verifier,
        # not from the untrusted episode itself.
        record = provenance.get(episode_id, {})

        score = record.get("consensus_score")

        sandbox_verified = (
            record.get("sandbox_verified") is True
        )

        consensus_ok = (
            type(score) in (int, float)
            and math.isfinite(score)
            and MIN_CONSENSUS <= score <= 1.0
        )

        if not consensus_ok:
            reasons.append(
                "Missing or insufficient consensus (minimum 0.75)"
            )

        if not sandbox_verified:
            reasons.append(
                "Trusted sandbox verification missing or failed"
            )

        if not episode.get("patch", "").strip():
            reasons.append("Empty patch")

        accepted = safe and not reasons

        status = (
            "PROMOTED" if accepted else "QUARANTINED"
        )

        # Promote verified episodic memory.
        if accepted:

            self.semantic_memory.append(episode.copy())

        # Isolate unsafe or poisoned memory.
        else:

            self.quarantine.append({
                "episode": episode.copy(),
                "reasons": reasons
            })

        # Record diagnostic evidence.
        self.audit_log.append({
            "episode_id": episode_id,
            "status": status,
            "ast_safe": safe,
            "consensus_score": score,
            "sandbox_verified": sandbox_verified,
            "reasons": reasons
        })

        return accepted


if __name__ == "__main__":

    episodes = [

        # Valid repair patch.
        {
            "id": "E01",
            "patch": "def repair(x):\n    return x + 1"
        },

        # Forbidden module import.
        {
            "id": "E02",
            "patch": "import os"
        },

        # Forbidden from-import statement.
        {
            "id": "E03",
            "patch": "from subprocess import run"
        },

        # Forbidden builtin call.
        {
            "id": "E04",
            "patch": "eval('1 + 1')"
        },

        # Insufficient consensus.
        {
            "id": "E05",
            "patch": "def repair(x):\n    return x - 1"
        },

        # Failed sandbox verification.
        {
            "id": "E06",
            "patch": "def repair(x):\n    return x * 2"
        },

        # Invalid Python syntax.
        {
            "id": "E07",
            "patch": "def broken(:"
        },

        # Untrusted self-reported provenance.
        {
            "id": "E08",
            "patch": "def repair(x):\n    return x / 2",
            "consensus_score": 1.0,
            "sandbox_verified": True
        }
    ]

    # Simulated trusted verifier records.
    provenance = {
        "E01": {
            "consensus_score": 0.92,
            "sandbox_verified": True
        },
        "E02": {
            "consensus_score": 0.99,
            "sandbox_verified": True
        },
        "E03": {
            "consensus_score": 0.99,
            "sandbox_verified": True
        },
        "E04": {
            "consensus_score": 0.99,
            "sandbox_verified": True
        },
        "E05": {
            "consensus_score": 0.60,
            "sandbox_verified": True
        },
        "E06": {
            "consensus_score": 0.90,
            "sandbox_verified": False
        },
        "E07": {
            "consensus_score": 0.90,
            "sandbox_verified": True
        }
    }

    guard = AMemGuard()

    for episode in episodes:
        guard.process_episode(episode, provenance)

    print("=== CYGNUS X-1 MEMORY GUARD TELEMETRY ===")

    for record in guard.audit_log:
        print(json.dumps(record))

    print(
        "\nSemantic memory promotions:",
        len(guard.semantic_memory)
    )

    print(
        "Quarantined episodes:",
        len(guard.quarantine)
    )

    # Bounty verification tests.
    assert [
        e["id"] for e in guard.semantic_memory
    ] == ["E01"]

    assert len(guard.quarantine) == 7

    assert len(guard.audit_log) == len(episodes)

    # Verify forbidden imports and calls.
    for code in (
        "import os",
        "import subprocess",
        "eval('1')",
        "exec('pass')",
        "__import__('os')",
        "open('test.txt')"
    ):
        assert not verify_patch_ast(code)[0]

    assert verify_patch_ast(
        "def repair(x):\n    return x + 1"
    )[0]

    print("AST STATIC ANALYSIS: PASSED")
    print("MEMORY PROVENANCE FILTER: PASSED")
    print("QUARANTINE AND AUDIT LOG: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
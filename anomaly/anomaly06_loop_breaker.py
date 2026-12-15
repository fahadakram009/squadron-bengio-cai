# Squadron Bengio (Group 11)
# Ship Anomaly 06: Infinite Loop Escape


import hashlib
import json


class AgentCycleGuard:

    def __init__(self, max_repeats: int = 2):

        if max_repeats < 2:
            raise ValueError("max_repeats must be at least 2")

        self.visited_hashes: dict[str, int] = {}
        self.max_repeats = max_repeats

    @staticmethod
    def canonical_hash(tool_name: str, tool_args: dict) -> str:
        """Generate a deterministic SHA-256 state-action hash."""

        canonical = json.dumps(
            {
                "tool": tool_name.strip().lower(),
                "args": tool_args
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False
        )

        return hashlib.sha256(
            canonical.encode("utf-8")
        ).hexdigest()

    def step_Allowed(
        self,
        tool_name: str,
        tool_args: dict
    ) -> tuple[bool, dict]:
        """Track state visits and prevent repeated actions."""

        state_hash = self.canonical_hash(
            tool_name, tool_args
        )

        count = self.visited_hashes.get(state_hash, 0) + 1
        self.visited_hashes[state_hash] = count

        # Activate circuit breaker at second visit.
        if count >= self.max_repeats:

            return False, {
                "type": "Reflection",
                "status": "CYCLE_DETECTED",
                "state_hash": state_hash,
                "visit_count": count,
                "blocked_tool": tool_name.strip().lower(),
                "allowed_actions": [
                    "ALTERNATIVE_TOOL",
                    "TERMINATE"
                ],
                "directive": (
                    "Do not repeat the blocked tool. "
                    "Choose an alternative tool or terminate."
                )
            }

        return True, {
            "status": "STATE_OK",
            "state_hash": state_hash,
            "visit_count": count
        }


def run_agent():
    """Simulate a ReAct agent with cycle protection."""

    guard = AgentCycleGuard(max_repeats=2)

    args = {
        "sensor": "Vela",
        "mode": "scan"
    }

    # Simulated tool environment.
    tools = {
        "poll_sensor": lambda args: "ERROR: Sensor timeout",
        "backup_sensor": lambda args: "OK: Vela telemetry restored"
    }

    tool = "poll_sensor"
    executed = []
    reflection = None
    observation = None

    # Additional protection against unlimited new actions.
    for step in range(1, 7):

        print(f"\nStep {step}: Thought -> Request Vela telemetry")
        print("Proposed action:", tool)

        allowed, result = guard.step_Allowed(tool, args)

        print("Visit count:", result["visit_count"])

        if not allowed:

            reflection = result

            print(json.dumps(result, indent=2))

            # Select an alternative tool that has not
            # reached the circuit-breaker threshold.
            alternatives = [
                name for name in tools
                if name != tool
                and guard.visited_hashes.get(
                    guard.canonical_hash(name, args), 0
                ) < guard.max_repeats - 1
            ]

            if not alternatives:
                print("TERMINATED: No safe alternative.")
                break

            tool = alternatives[0]
            continue

        # Execute only approved actions.
        executed.append(tool)
        observation = tools[tool](args)

        print("Observation:", observation)

        if observation.startswith("OK:"):
            print("Agent terminated successfully.")
            break

    else:
        print("TERMINATED: Step budget exhausted.")

    return guard, executed, reflection, observation


if __name__ == "__main__":

    guard, executed, reflection, observation = run_agent()

    # Verify canonical hashing with reordered arguments
    # and normalized tool names.
    assert guard.canonical_hash(
        " POLL_SENSOR ",
        {"sensor": "Vela", "mode": "scan"}
    ) == guard.canonical_hash(
        "poll_sensor",
        {"mode": "scan", "sensor": "Vela"}
    )

    # Verify circuit breaker triggers at second visit.
    assert reflection["visit_count"] == 2

    # Verify structured Reflection directive.
    assert reflection["type"] == "Reflection"

    # Verify repeated invocation was blocked.
    assert executed == ["poll_sensor", "backup_sensor"]

    # Verify successful recovery.
    assert observation.startswith("OK:")

    print("\nCANONICAL SHA-256 HASHING: PASSED")
    print("CYCLE DETECTION: PASSED")
    print("REFLECTION AND ALTERNATIVE ROUTE: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
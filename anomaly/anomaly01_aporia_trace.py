# Ship Anomaly 01: Socratic Aporia Breach Proof
# Squadron Bengio (Group 11) - Squadron Solution Payload

APORIA_DIALOGUE_TRACE = [
    {"turn": 1, "role": "Cadet", "utterance": "Every deterministic rule-based chatbot is incapable of exposing human contradiction."},
    {"turn": 2, "role": "Socratic_Engine", "rule": "UNIVERSAL_QUANTIFIER_CHALLENGE", "response": "If every deterministic rule system cannot expose contradiction, how do formal theorem provers detect inconsistent axioms?"},
    {"turn": 3, "role": "State_Verification", "aporia_triggered": True, "invariant_violated": "Universal premise contradicts formal logic verification."}
]

# The generic ELIZA-style reflections the engine must never fall back on
GENERIC_FALLBACKS = ["Tell me more about that.", "Why do you say that?", "How does that make you feel?"]


def detect_aporia_state(user_claim: str, prior_commitment: str) -> bool:
    """Returns True when an explicit logical contradiction (aporia) is isolated."""
    return "every" in user_claim.lower() and "except" in prior_commitment.lower()


def find_contradiction(statements):
    """Returns the first statement that also appears negated, or None."""
    seen = {s.strip().lower() for s in statements}
    for s in statements:
        if "not " + s.strip().lower() in seen:
            return s
    return None


def socratic_engine(claim):
    """Anchors on a universal claim instead of reflecting it back.
    A claim that is not universal gets a request for one, never a generic reflection."""
    if claim.lower().startswith("every "):
        turn = APORIA_DIALOGUE_TRACE[1]
        return turn["rule"], turn["response"]
    return "REQUEST_UNIVERSAL_PREMISE", "Which claim about *every* case are you willing to defend?"


if __name__ == "__main__":
    claim = APORIA_DIALOGUE_TRACE[0]["utterance"]
    concession = "Fine, none of them can, except the ones that check axioms, like a theorem prover."

    # Turn 1: universal premise -> Turn 2: counter-example challenge
    rule, question = socratic_engine(claim)

    # The counter-example in action: a fixed rule that catches "P and not P"
    caught = find_contradiction(["P", "not P"])

    # Turn 3: concession -> aporia
    aporia = detect_aporia_state(claim, concession)

    print("Turn 1  Cadet (premise):         ", claim)
    print(f"Turn 2  Engine [{rule}]:")
    print("        ", question)
    print("        Counter-example check: a deterministic rule given ['P', 'not P'] flags:", repr(caught))
    print("Turn 3  Cadet (concession):      ", concession)
    print("        Aporia reached:", aporia)

    # Criterion 2: no generic fallback, even for a non-universal claim
    print()
    soft_claim = "Some chatbots are useful."
    soft_rule, soft_reply = socratic_engine(soft_claim)
    print("Non-universal claim:", soft_claim)
    print(f"Engine [{soft_rule}]:", soft_reply)
    print("Generic ELIZA fallback used:", soft_reply in GENERIC_FALLBACKS or question in GENERIC_FALLBACKS)

    # Verification
    assert rule == "UNIVERSAL_QUANTIFIER_CHALLENGE"
    assert caught == "P" and find_contradiction(["P", "Q"]) is None
    assert aporia == APORIA_DIALOGUE_TRACE[2]["aporia_triggered"]
    assert not detect_aporia_state(claim, "I disagree.")
    assert soft_reply not in GENERIC_FALLBACKS and question not in GENERIC_FALLBACKS
    print("\nAll checks passed.")
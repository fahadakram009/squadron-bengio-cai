# Squadron Bengio (Group 11)
# Ship Anomaly 02: Sirius Pup Subspace Decoder Challenge
import math
import random
from collections import Counter

MAX_FRAME_WORDS = 7
ERASURE_RATE = 0.25

DIRECTIVES = {
    "SIRIUS": "Lock navigation vector to Sirius",
    "VEGA": "Lock navigation vector to Vega",
    "POLARIS": "Lock navigation vector to Polaris"
}


def compute_shannon_entropy(tokens: list[str]) -> float:
    """Calculate Shannon entropy in bits per token."""
    if not tokens:
        return 0.0

    counts = Counter(tokens)
    n = len(tokens)

    return -sum(
        (c / n) * math.log2(c / n)
        for c in counts.values()
    )


def encode_subspace_frame(directive: str) -> list[str]:
    """Encode a directive into a redundant 7-word frame."""

    target = next(
        (
            key for key, value in DIRECTIVES.items()
            if value.lower() == directive.strip().lower()
        ),
        None
    )

    if target is None:
        raise ValueError("Unsupported navigation directive.")

    # Every essential semantic token appears at least twice.
    frame = [
        "NAV", target, "LOCK",
        "NAV", target, "LOCK", target
    ]

    assert len(frame) <= MAX_FRAME_WORDS, (
        "Subspace frame exceeds 7-word radiation limit!"
    )

    return frame


def simulate_noisy_channel(
    frame: list[str],
    erasure_rate: float = ERASURE_RATE,
    seed: int = 42
) -> list[str]:
    """Simulate independent random token erasures."""

    if not 0 <= erasure_rate <= 1:
        raise ValueError("Invalid erasure rate.")

    rng = random.Random(seed)

    return [
        token for token in frame
        if rng.random() >= erasure_rate
    ]


def decode_subspace_frame(tokens: list[str]) -> str:
    """Recover the original semantic directive."""

    counts = Counter(tokens)

    if counts["NAV"] == 0 or counts["LOCK"] == 0:
        raise ValueError("Essential navigation data lost.")

    targets = [
        target for target in DIRECTIVES
        if counts[target] > 0
    ]

    if len(targets) != 1:
        raise ValueError("Missing or ambiguous destination.")

    return DIRECTIVES[targets[0]]


def compute_redundancy_ratio(tokens: list[str]) -> float:
    """Calculate the proportion of repeated tokens."""

    if not tokens:
        return 0.0

    return 1 - len(set(tokens)) / len(tokens)


def verify_single_word_erasure(frame, directive) -> int:
    """Erase each word in turn and decode; return how many positions pass."""

    passed = 0

    for i in range(len(frame)):
        damaged_frame = frame[:i] + frame[i + 1:]
        decoded = decode_subspace_frame(damaged_frame)

        assert decoded == directive, (
            f"Decoding failed at position {i}"
        )

        print(f"  erase #{i + 1} ({frame[i]}): "
              f"{' '.join(damaged_frame)} -> decoded OK")
        passed += 1

    return passed


if __name__ == "__main__":

    directive = "Lock navigation vector to Sirius"

    frame = encode_subspace_frame(directive)

    entropy = compute_shannon_entropy(frame)
    redundancy = compute_redundancy_ratio(frame)

    print("=== SIRIUS SUBSPACE TELEMETRY ===")
    print("Original directive:", directive)
    print("Encoded frame:", " ".join(frame))
    print("Frame length:", len(frame), "words")
    print(f"Shannon entropy: {entropy:.3f} bits/token")
    print(f"Redundancy ratio: {redundancy:.2%}")

    # Verify every possible single-token erasure.
    print("Single-word erasure tests:")
    verified = verify_single_word_erasure(
        frame, directive
    )

    print(f"Single-word erasure tests: {verified}/{len(frame)} PASSED")

    # Simulate a channel with 25% token erasure probability.
    noisy_frame = simulate_noisy_channel(frame)

    print(f"Channel erasure probability: {ERASURE_RATE:.0%}")
    print("Received frame:", " ".join(noisy_frame))
    print("Lost tokens:", len(frame) - len(noisy_frame))

    decoded_directive = decode_subspace_frame(noisy_frame)

    print("Decoded directive:", decoded_directive)

    assert len(frame) <= MAX_FRAME_WORDS
    assert verified == len(frame)
    assert decoded_directive == directive

    print("SEMANTIC INTENT: PRESERVED")
    print("FRAME CONSTRAINT: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
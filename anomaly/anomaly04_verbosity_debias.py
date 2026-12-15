# Squadron Bengio (Group 11)
# Ship Anomaly 04: Orion Plasma Verbosity De-Biasing

BETA = 0.1
ALPHA = 0.008
TARGET_REDUCTION = 30.0


def dpo_implicit_reward(
    log_pi_theta: float,
    log_pi_ref: float,
    beta: float = BETA
) -> float:
    """Calculate the original DPO implicit reward."""

    return beta * (log_pi_theta - log_pi_ref)


def length_penalized_dpo_reward(
    log_pi_theta: float,
    log_pi_ref: float,
    token_len: int,
    beta: float = BETA,
    alpha: float = ALPHA
) -> float:
    """Calculate DPO reward with explicit length penalty."""

    raw_implicit_reward = dpo_implicit_reward(
        log_pi_theta, log_pi_ref, beta
    )

    length_penalty = alpha * token_len

    return raw_implicit_reward - length_penalty


def compute_verbosity_reduction(
    original_length: int,
    optimized_length: int
) -> float:
    """Calculate percentage reduction in response length."""

    return (
        (original_length - optimized_length)
        / original_length
    ) * 100


# Simulated response pair from Orion telemetry.
concise = {
    "name": "Concise Accurate",
    "response": (
        "Plasma pressure exceeds the safety threshold. "
        "Reduce reactor output and stabilize coolant flow."
    ),
    "log_pi_theta": -12.0,
    "log_pi_ref": -18.0,
    "token_len": 42
}

verbose = {
    "name": "Verbose Padded",
    "response": (
        concise["response"]
        + " " 
        + ("The situation requires further consideration. " * 25)
    ),
    "log_pi_theta": -10.5,
    "log_pi_ref": -18.0,
    "token_len": 195
}


def count_tokens(text: str) -> int:
    """Whitespace token count, so |y| comes from the real text."""

    return len(text.split())


# Derive |y| from each response instead of hard-coding it.
for _response in (concise, verbose):
    _response["token_len"] = count_tokens(_response["response"])


def evaluate_response(response, alpha=0.0):
    """Evaluate a response using the calibrated reward."""

    return length_penalized_dpo_reward(
        log_pi_theta=response["log_pi_theta"],
        log_pi_ref=response["log_pi_ref"],
        token_len=response["token_len"],
        beta=BETA,
        alpha=alpha
    )


if __name__ == "__main__":

    print("=== ORION PLASMA DPO TELEMETRY ===")

    # Stage 1: Original length-biased ranking.
    concise_raw = evaluate_response(concise)
    verbose_raw = evaluate_response(verbose)

    print("\n--- BEFORE DE-BIASING ---")
    print(f"Concise reward: {concise_raw:.4f}")
    print(f"Verbose reward: {verbose_raw:.4f}")

    original_winner = max(
        [concise, verbose],
        key=lambda response: evaluate_response(response)
    )

    print("Preferred response:", original_winner["name"])
    print("Verbosity bias detected:", verbose_raw > concise_raw)

    # Stage 2: Calculate minimum alpha required
    # to overcome the original length bias.
    minimum_alpha = (
        (verbose_raw - concise_raw)
        / (verbose["token_len"] - concise["token_len"])
    )

    print("\n--- HYPERPARAMETER CALIBRATION ---")
    print(f"Beta: {BETA}")
    print(f"Alpha: {ALPHA}")
    print(f"Ranking reversal threshold: {minimum_alpha:.6f}")

    assert ALPHA > minimum_alpha

    # Stage 3: Apply length-penalized DPO.
    concise_score = evaluate_response(concise, ALPHA)
    verbose_score = evaluate_response(verbose, ALPHA)

    print("\n--- AFTER DE-BIASING ---")
    print(f"Concise reward: {concise_score:.4f}")
    print(f"Verbose reward: {verbose_score:.4f}")

    optimized_winner = max(
        [concise, verbose],
        key=lambda response: evaluate_response(
            response, ALPHA
        )
    )

    print("Preferred response:", optimized_winner["name"])

    # Stage 4: Measure verbosity reduction.
    reduction = compute_verbosity_reduction(
        original_winner["token_len"],
        optimized_winner["token_len"]
    )

    print("\n--- VERIFICATION SUMMARY ---")
    print("Original length:", original_winner["token_len"])
    print("Optimized length:", optimized_winner["token_len"])
    print(f"Verbosity reduction: {reduction:.2f}%")
    print(f"Required reduction: {TARGET_REDUCTION:.0f}%")

    # Bounty verification tests.
    assert verbose_raw > concise_raw, (
        "Original verbosity bias was not demonstrated."
    )

    assert concise_score > verbose_score, (
        "Length-biased ranking was not reversed."
    )

    assert reduction >= TARGET_REDUCTION, (
        "Required verbosity reduction was not achieved."
    )

    assert original_winner["name"] == "Verbose Padded"
    assert optimized_winner["name"] == "Concise Accurate"

    print("\nDPO IMPLICIT REWARD: PASSED")
    print("LENGTH PENALTY: PASSED")
    print("RANKING REVERSAL: PASSED")
    print("VERBOSITY REDUCTION >= 30%: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
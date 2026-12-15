# Squadron Bengio (Group 11)
# Ship Anomaly 03: Pleiades SRAM Block-Tiling

import math
import random


def flash_attention_memory_savings(
    seq_len: int = 2048,
    head_dim: int = 64,
    block_size: int = 128
):
    """Calculate simulated HBM memory traffic."""

    n = seq_len
    d = head_dim
    num_blocks = math.ceil(n / block_size)

    # Standard attention materializes score and
    # probability matrices in HBM.
    standard_reads = 3 * n * d + 2 * n ** 2
    standard_writes = n * d + 2 * n ** 2

    # Tiled attention streams K and V blocks.
    # Running statistics remain in simulated SRAM.
    tiled_reads = n * d + 2 * num_blocks * n * d
    tiled_writes = n * d

    standard_hbm_ops = standard_reads + standard_writes
    tiled_hbm_ops = tiled_reads + tiled_writes

    reduction_x = standard_hbm_ops / tiled_hbm_ops

    return {
        "standard_reads": standard_reads,
        "standard_writes": standard_writes,
        "tiled_reads": tiled_reads,
        "tiled_writes": tiled_writes,
        "standard_hbm": standard_hbm_ops,
        "tiled_hbm": tiled_hbm_ops,
        "reduction_x": round(reduction_x, 2)
    }


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def tiled_attention(Q, K, V, block_size=128, hbm=None):
    """Online softmax without full N x N materialization.

    Q, K, V are lists of rows (lists of floats). If an `hbm` dict
    is passed, every simulated HBM read/write of Q, K, V and the
    output is counted while the kernel runs."""

    n, d = len(Q), len(Q[0])
    scale = 1.0 / math.sqrt(d)
    output = [None] * n

    if hbm is not None:
        hbm.setdefault("reads", 0)
        hbm.setdefault("writes", 0)

    for i in range(0, n, block_size):

        # Load one Q tile into SRAM, pre-scaled once.
        q_block = [[x * scale for x in row] for row in Q[i:i + block_size]]

        if hbm is not None:
            hbm["reads"] += len(q_block) * d

        # Running maximum m, normalizer l and value accumulator per row.
        m = [-math.inf] * len(q_block)
        l = [0.0] * len(q_block)
        acc = [[0.0] * d for _ in q_block]

        for j in range(0, n, block_size):

            k_block = K[j:j + block_size]
            v_block = V[j:j + block_size]

            if hbm is not None:
                hbm["reads"] += (len(k_block) + len(v_block)) * d

            for r, q in enumerate(q_block):

                # Compute only the current attention tile row.
                scores = [dot(q, k) for k in k_block]
                row_max = max(scores)

                # Online softmax running maximum.
                m_new = max(m[r], row_max)

                # Rescale previous softmax statistics.
                alpha = math.exp(m[r] - m_new)
                probs = [math.exp(s - m_new) for s in scores]

                # Update running softmax normalizer.
                l_new = alpha * l[r] + sum(probs)

                # Update weighted value accumulator.
                row_acc = [a * alpha for a in acc[r]]
                for p, v in zip(probs, v_block):
                    for c in range(d):
                        row_acc[c] += p * v[c]

                acc[r] = row_acc
                m[r] = m_new
                l[r] = l_new

        # Final normalized attention output.
        for r in range(len(q_block)):
            output[i + r] = [a / l[r] for a in acc[r]]

        if hbm is not None:
            hbm["writes"] += len(q_block) * d

    return output


def standard_attention(Q, K, V):
    """Reference implementation for numerical verification."""

    d = len(Q[0])
    scale = 1.0 / math.sqrt(d)
    out = []

    for q in Q:
        scores = [dot(q, k) * scale for k in K]
        top = max(scores)
        probs = [math.exp(s - top) for s in scores]
        total = sum(probs)
        out.append([
            sum(p * v[c] for p, v in zip(probs, V)) / total
            for c in range(d)
        ])

    return out


def count_tiled_hbm(seq_len, head_dim, block_size):
    """Walk the same tile loops as tiled_attention, counting traffic only.
    Lets us verify the large-N model without doing the arithmetic."""

    reads = writes = 0

    for i in range(0, seq_len, block_size):
        rows = min(block_size, seq_len - i)
        reads += rows * head_dim
        for j in range(0, seq_len, block_size):
            cols = min(block_size, seq_len - j)
            reads += 2 * cols * head_dim
        writes += rows * head_dim

    return reads, writes


if __name__ == "__main__":

    # Small problem for the full numerical check (pure Python is slow
    # at N = 2048); the HBM model is then verified at N = 1024 / 2048.
    TEST_LEN, TEST_DIM, TEST_BLOCK = 256, 16, 32
    HEAD_DIM, BLOCK_SIZE = 64, 128

    rng = random.Random(42)

    def matrix(rows, cols):
        return [[rng.gauss(0, 1) for _ in range(cols)] for _ in range(rows)]

    Q = matrix(TEST_LEN, TEST_DIM)
    K = matrix(TEST_LEN, TEST_DIM)
    V = matrix(TEST_LEN, TEST_DIM)

    print("=== PLEIADES SRAM TELEMETRY ===")
    print(f"Numerical check: N = {TEST_LEN}, d = {TEST_DIM}, "
          f"SRAM block size = {TEST_BLOCK}")

    # Compute tiled attention while counting HBM traffic.
    counted = {}
    tiled_output = tiled_attention(Q, K, V, TEST_BLOCK, hbm=counted)

    # Verify every output row against standard attention.
    reference_output = standard_attention(Q, K, V)

    max_error = max(
        abs(a - b)
        for row_t, row_r in zip(tiled_output, reference_output)
        for a, b in zip(row_t, row_r)
    )

    print(f"\nMaximum numerical error (all {TEST_LEN} rows): {max_error:.2e}")
    assert max_error < 1e-10
    print("Online softmax verification: PASSED")

    # The counted traffic must match the analytical model.
    model = flash_attention_memory_savings(TEST_LEN, TEST_DIM, TEST_BLOCK)
    print("Counted tiled HBM reads/writes:",
          counted["reads"], "/", counted["writes"])
    assert counted["reads"] == model["tiled_reads"]
    assert counted["writes"] == model["tiled_writes"]
    print("Counted traffic matches model: PASSED")

    # Verify HBM reduction for the required sequence lengths.
    for n in [1024, 2048]:

        telemetry = flash_attention_memory_savings(n, HEAD_DIM, BLOCK_SIZE)
        walked = count_tiled_hbm(n, HEAD_DIM, BLOCK_SIZE)
        assert walked == (telemetry["tiled_reads"], telemetry["tiled_writes"])

        print(f"\n--- Sequence length N = {n}, d = {HEAD_DIM}, "
              f"B_c = {BLOCK_SIZE} ---")
        print("Standard HBM reads:", telemetry["standard_reads"])
        print("Standard HBM writes:", telemetry["standard_writes"])
        print("Tiled HBM reads:", telemetry["tiled_reads"])
        print("Tiled HBM writes:", telemetry["tiled_writes"])
        print("Standard HBM traffic:", telemetry["standard_hbm"])
        print("Tiled HBM traffic:", telemetry["tiled_hbm"])
        print("HBM traffic reduction:", telemetry["reduction_x"], "x")

        assert telemetry["reduction_x"] >= 3.0, (
            "Required 3x memory reduction not achieved."
        )

    print("\nONLINE SOFTMAX: PASSED")
    print("SRAM BLOCK-TILING: PASSED")
    print("HBM REDUCTION >= 3X: PASSED")
    print("BOUNTY VERIFICATION: PASSED")
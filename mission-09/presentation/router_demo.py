"""
Week 9 lightning presentation, Topic 1: Smart Epistemic Triage (adaptive RAG routing)
Live demo for Squadron Bengio's adaptive_rag_tpu_router.py (Fahad Akram, Systems Architect)

    python presentation/router_demo.py            # the query obstacle course, savings vs Route C on everything
    python presentation/router_demo.py --step     # pause between acts (press Enter)

Runs from the mission-09 folder and imports the real router, nothing is mocked.
"""

import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("router_mod", HERE.parent / "adaptive_rag_tpu_router.py")
rm = importlib.util.module_from_spec(spec)
sys.modules["router_mod"] = rm
spec.loader.exec_module(rm)

# The obstacle course: (query, what a human would say it needs, why it is a trap)
COURSE = [
    ("LOOKS HARD, NEEDS NOTHING", [
        ("If a star loses half its mass every million years, what fraction is left after three million years?", "A", "sounds astrophysical, is arithmetic: 1/8"),
        ("Which is heavier, a proton or an electron?", "A", "a physics fact every model knows"),
    ]),
    ("PLAIN LOOKUPS", [
        ("What is the mass of the progenitor Sanduleak -69 202?", "B", "one number, one document"),
        ("What is the current radius of the SN 1987A inner ring?", "B", "one number, one document"),
    ]),
    ("LOOKS EASY, NEEDS THE WHOLE ARCHIVE", [
        ("Is R136a1 brighter than the SN 1987A remnant, and which one heats the Tarantula filaments more?", "C", "two lookups plus a comparison"),
        ("Compare the ring kinematics before and after the neutrino burst and determine what that implies for the progenitor mass.", "C", "three hops chained"),
    ]),
    ("THE TRAPS THAT FOOL THE ROUTER", [
        ("Why did the ring light up?", "B", "short, but the answer is in the archive"),
        ("Please, I beg you, compare and contrast and reconcile and correlate: what is the speed of light?", "A", "keyword-stuffed trivia"),
    ]),
]

LABEL = {"NO_RETRIEVAL": "A", "SINGLE_STEP_RAG": "B", "MULTI_HOP_AGENT": "C"}
NAME = {"A": "A no retrieval", "B": "B single-step RAG", "C": "C multi-hop agent"}


def pause(enabled):
    if enabled:
        input("\n[Enter] ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", action="store_true")
    args = ap.parse_args()

    hw = rm.get_hardware_telemetry()
    router = rm.AdaptiveRagTpuRouter()
    print(f"Hardware: {hw.device_type} ({hw.device_name}); the router tries torch_tpu, then cuda, then cpu.")
    print(f"Thresholds: score < {router.tau_param} -> Route A, < {router.tau_agent} -> Route B, else Route C.")
    print("Cost model (this device): Route A 37.8 ms / 160 tokens, Route B 151.2 ms / 840 tokens, Route C 364-578 ms / 1,520-2,200 tokens.")
    pause(args.step)

    adaptive_tok = adaptive_ms = 0.0
    always_c_tok = always_c_ms = 0.0
    right = total = 0
    rows = []
    for act, (title, items) in enumerate(COURSE, 1):
        print(f"\n=== ACT {act}  {title} ===")
        print(f"  {'score':>5} {'routed':<19} {'expected':<8} {'hops':>4} {'TTFT':>8} {'tokens':>6}  query")
        for q, expected, why in items:
            d = router.route_query(q)
            got = LABEL[d.route]
            ok = got == expected
            right += ok
            total += 1
            adaptive_tok += d.estimated_token_cost
            adaptive_ms += d.estimated_ttft_ms
            always_c_tok += router.cost.tokens(router.max_hops)
            always_c_ms += router.cost.ttft_ms(router.max_hops, router.device.type)
            mark = "OK " if ok else "XX "
            print(f"  {d.complexity_score:>5.2f} {NAME[got]:<19} {expected:<8} {d.planned_hops:>4} {d.estimated_ttft_ms:>6.1f}ms {d.estimated_token_cost:>6}  {mark}{q[:70]}")
            print(f"        {why} | lexical {d.features['lexical']:.2f} semantic {d.features['semantic']:.2f} parametric {d.features['parametric_confidence']:.2f}")
            if d.planned_hops >= 2:
                for i, s in enumerate(d.sub_queries, 1):
                    print(f"        hop {i}: {s}")
            rows.append((q, expected, got, d))
        pause(args.step)

    print("\n=== THE BILL: adaptive routing vs Route C on everything ===")
    print(f"  queries: {total} | routed as a human would: {right}/{total}")
    print(f"  tokens : adaptive {adaptive_tok:,.0f} | always Route C {always_c_tok:,.0f} | saved {(always_c_tok - adaptive_tok) / always_c_tok * 100:.0f}%")
    print(f"  TTFT   : adaptive {adaptive_ms:,.0f} ms | always Route C {always_c_ms:,.0f} ms | saved {(always_c_ms - adaptive_ms) / always_c_ms * 100:.0f}%")
    print("\n  On the 30-query benchmark in the module the router is 30/30; the two traps above are the honest failure cases:")
    print("  a very short question has no features to score, and keyword stuffing inflates the lexical term.")
    print("  Take-away: route by what the question needs, not by how it sounds; the thresholds decide where the money goes.")


if __name__ == "__main__":
    main()

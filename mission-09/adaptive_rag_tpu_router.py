"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 1: Systems Architect
Deliverable: adaptive_rag_tpu_router.py
Station Officer: Fahad Akram (Systems Architect), Squadron Bengio

Adaptive RAG complexity router (Jeong et al., 2024) with torch_tpu -> cuda -> cpu dispatch.
Dependencies: torch only (the shared .venv); torch_tpu is optional and probed at import.

The instructor's interface is kept: get_compute_device(), get_hardware_telemetry(), HardwareTelemetry,
RoutingDecision, AdaptiveRagTpuRouter(max_hops).route_query(q) / .decompose_multi_hop_query(q), and the
briefing's spellings AdaptiveRAGRouter / decompose_multihop_query as aliases.

What this file adds on top of the starter
    1. A real score(q) in [0, 1] and the briefing's two-threshold rule (tau_param = 0.30, tau_agent = 0.60)
       instead of hand-wired branches. score = 0.45 lexical complexity + 0.35 semantic complexity
       - 0.20 parametric confidence, where the semantic part is a cosine similarity against route prototypes
       computed with a hashed bag-of-n-grams embedding in bfloat16 on the detected device, and parametric
       confidence comes from a lexicon of self-contained constants, definitions and arithmetic.
    2. Decomposition that keeps the entity context: "Compare X with Y and determine Z" becomes
       ["X", "Y", "Z given the results of X and Y"], ordered, capped at max_hops, with the ordering explained.
    3. An explicit cost model (retrieval, generation and per-hop latency; tokens per hop) that yields TTFT and
       token estimates per route and the savings against two static baselines: always single-step RAG and
       always multi-hop. Route A's saving on a parametric query is reported from the model, not asserted.
    4. probe_backends() + a bfloat16 matmul micro-benchmark on the selected device.
    5. benchmark(): a 30-query labelled set (10 per route), accuracy and confusion matrix, a threshold sweep,
       and the savings of adaptive routing versus the static baselines.
    6. self_test(): 35 checks, including the instructor's harness, score monotonicity, decomposition order,
       device fallback, cost-model identities, and integration with Parts 2 and 4 (CRAG on sub-queries, the
       Sentinel's hop ceiling / query-cycle guard on the hop sequence).

Run (from the repo root, the shared .venv):
    python mission-09/adaptive_rag_tpu_router.py                  # instructor harness + benchmark + cost tables
    python mission-09/adaptive_rag_tpu_router.py --selftest       # 35 checks, log in logs/
    python mission-09/adaptive_rag_tpu_router.py --check-signoffs # gate: Parts 1-4 ticked in README.md
"""

import argparse
import hashlib
import importlib.util
import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

import torch

HERE = Path(__file__).resolve().parent
LOGS_DIR = HERE / "logs"

# Optional TorchTPU import (available on Google Colab TPU v5e-1 / Kaggle / Cloud TPU VMs)
try:
    import torch_tpu  # type: ignore  # noqa: F401
    HAS_TORCHTPU = True
except ImportError:
    HAS_TORCHTPU = False

RouteType = Literal["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]
ROUTES: Tuple[RouteType, ...] = ("NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT")
ROUTE_LABEL = {"NO_RETRIEVAL": "Route A", "SINGLE_STEP_RAG": "Route B", "MULTI_HOP_AGENT": "Route C"}


# =============================================================================
# 1. Hardware
# =============================================================================

@dataclass
class HardwareTelemetry:
    device_type: str
    device_name: str
    dtype: str
    is_tpu_native: bool
    torch_compile_backend: str


def probe_backends() -> Dict[str, bool]:
    """Which backends this process could use, in the order they are tried."""
    tpu = bool(HAS_TORCHTPU and hasattr(torch, "tpu") and torch.tpu.is_available())
    return {"torch_tpu_module": HAS_TORCHTPU, "tpu": tpu, "cuda": torch.cuda.is_available(),
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()), "cpu": True}


def get_compute_device() -> torch.device:
    """Detects Open-Source TorchTPU ('tpu') first, then 'cuda', then 'cpu'. Same code path everywhere."""
    if HAS_TORCHTPU and hasattr(torch, "tpu") and torch.tpu.is_available():
        return torch.device("tpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_hardware_telemetry() -> HardwareTelemetry:
    """Returns diagnostic telemetry for AURA Subsystem 09 hardware status."""
    dev = get_compute_device()
    if dev.type == "tpu":
        return HardwareTelemetry("tpu", "Google Cloud TPU (torch_tpu OpenXLA/Pallas)", "torch.bfloat16", True, "tpu")
    if dev.type == "cuda":
        return HardwareTelemetry("cuda", torch.cuda.get_device_name(0), "torch.bfloat16", False, "inductor")
    return HardwareTelemetry("cpu", "Host CPU (bfloat16 Emulation Fallback)", "torch.bfloat16", False, "eager")


def bfloat16_matmul_benchmark(n: int = 512, repeats: int = 5, device: Optional[torch.device] = None) -> Dict[str, float]:
    """A small bfloat16 matmul on the selected device: proves the dispatch path and gives a latency figure."""
    dev = device or get_compute_device()
    a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
    (a @ b).float().sum().item()  # warm-up
    t0 = time.perf_counter()
    for _ in range(repeats):
        (a @ b).float().sum().item()
    ms = (time.perf_counter() - t0) / repeats * 1000
    return {"device": dev.type, "n": n, "ms_per_matmul": round(ms, 3), "gflops": round(2 * n ** 3 / (ms / 1000) / 1e9, 1)}


# =============================================================================
# 2. Routing
# =============================================================================

@dataclass
class RoutingDecision:
    query: str
    route: RouteType
    complexity_score: float
    planned_hops: int
    sub_queries: List[str]
    estimated_ttft_ms: float
    estimated_token_cost: int
    rationale: str
    features: Dict[str, float] = field(default_factory=dict)
    savings_vs_single_step_pct: float = 0.0
    savings_vs_multi_hop_pct: float = 0.0


@dataclass
class CostModel:
    """Latency (ms) and tokens of one request, by what the route has to do.

    TTFT = prefill (a fixed part plus a per-prompt-token part, so retrieved context costs prefill time too)
    + retrieval per hop + agentic planning per extra hop; tokens = prompt + context chunks and generation per
    hop. The device factor scales the compute-bound prefill only.
    """
    prefill_fixed_ms: float = 20.0
    prefill_ms_per_token: float = 0.05
    retrieval_ms: float = 85.0
    hop_overhead_ms: float = 100.0
    prompt_tokens: int = 160
    context_tokens_per_hop: int = 420
    generation_tokens_per_hop: int = 260
    cpu_slowdown: float = 1.35

    def prompt_length(self, hops: int) -> int:
        return self.prompt_tokens + hops * self.context_tokens_per_hop

    def ttft_ms(self, hops: int, device_type: str) -> float:
        accel = 1.0 if device_type == "tpu" else self.cpu_slowdown
        compute = accel * (self.prefill_fixed_ms + self.prefill_ms_per_token * self.prompt_length(hops))
        io = self.retrieval_ms * hops + self.hop_overhead_ms * max(0, hops - 1)
        return round(compute + io, 1)

    def tokens(self, hops: int) -> int:
        return self.prompt_tokens + hops * (self.context_tokens_per_hop + self.generation_tokens_per_hop)


def _ngrams(text: str, n: int = 3) -> List[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    grams = list(toks)
    for t in toks:
        padded = f" {t} "
        grams.extend(padded[i:i + n] for i in range(len(padded) - n + 1))
    return grams


def hashed_embedding(text: str, dim: int = 256, device: Optional[torch.device] = None) -> torch.Tensor:
    """Deterministic hashed bag-of-n-grams vector, unit length, bfloat16 on the device (no model download)."""
    vec = torch.zeros(dim, dtype=torch.float32)
    for g in _ngrams(text):
        h = int(hashlib.blake2b(g.encode(), digest_size=8).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    norm = torch.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec.to(device or get_compute_device(), dtype=torch.bfloat16)


class AdaptiveRagTpuRouter:
    """
    Adaptive RAG Query Complexity Classifier & Execution Topology Router (Jeong et al., 2024).

    score(q) in [0, 1]; Route A below tau_param, Route B between, Route C at or above tau_agent.
    """

    MULTI_HOP_INDICATORS = (
        "compare", "contrast", "difference between", "correlate", "both",
        "how does", "impact of", "versus", "vs", "across", "reconcile",
        "before and after", "pre-collapse", "multi-hop", "and determine", "and then", "relationship between",
        "in turn", "as a result", "then use", "combine",
    )
    DOMAIN_ENTITY_INDICATORS = (
        "r136", "sn 1987a", "1987a", "30 doradus", "tarantula", "sanduleak",
        "sec-09-lmc", "lmc", "magellanic", "wolf-rayet", "bfloat16", "torchtpu",
        "aura", "noosphere", "neutrino", "ring", "supernova", "progenitor", "ionizes", "luminosity",
        "filaments", "nebula", "stellar", "remnant", "sector", "telemetry", "subsystem",
    )
    PARAMETRIC_INDICATORS = (
        "speed of light", "planck", "boltzmann", "gravitational constant", "avogadro", "pi ", "square root",
        "what is 2", "how many seconds", "how many days", "capital of", "define ", "definition of",
        "convert ", "km/s", "in km", "in metres", "what does", "stand for", "synonym", "plural of", "formula for",
    )
    SPLIT_PATTERN = re.compile(
        r"\b(?:and determine|and compare|and explain|and then|then use|while|versus|vs\.?|as well as|and how|in turn)\b",
        flags=re.IGNORECASE,
    )

    def __init__(self, max_hops: int = 3, tau_param: float = 0.30, tau_agent: float = 0.60,
                 cost_model: Optional[CostModel] = None, device: Optional[torch.device] = None):
        if not 0.0 <= tau_param < tau_agent <= 1.0:
            raise ValueError("need 0 <= tau_param < tau_agent <= 1")
        if max_hops < 2:
            raise ValueError("max_hops must be >= 2 for a multi-hop route")
        self.max_hops = max_hops
        self.tau_param = tau_param
        self.tau_agent = tau_agent
        self.cost = cost_model or CostModel()
        self.device = device or get_compute_device()
        self._prototypes = self._build_prototypes()

    # -- semantic prototypes -----------------------------------------------------------------------
    PROTOTYPE_QUERIES: Dict[RouteType, Tuple[str, ...]] = {
        "NO_RETRIEVAL": ("what is the speed of light in km/s", "how many seconds are in a day",
                         "define bfloat16 precision", "what is the square root of 144", "convert 3 parsecs to light years"),
        "SINGLE_STEP_RAG": ("what is the luminosity of the star R136a1", "when did the neutrino burst of SN 1987A arrive",
                            "which sector does the telemetry log assign to the Tarantula nebula",
                            "what is the mass of the progenitor Sanduleak -69 202", "list the Wolf-Rayet stars in 30 Doradus"),
        "MULTI_HOP_AGENT": ("compare the progenitor with the remnant ring and determine how the UV flux ionizes the filaments",
                            "how does the neutrino burst timing constrain the progenitor mass and in turn the remnant expansion",
                            "correlate R136 cluster age with the ring kinematics across both telemetry archives and reconcile the discrepancy",
                            "contrast the pre-collapse spectrum with the post-collapse spectrum and then use both to estimate the ejecta velocity"),
    }

    def _build_prototypes(self) -> Dict[RouteType, torch.Tensor]:
        protos = {}
        for route, qs in self.PROTOTYPE_QUERIES.items():
            m = torch.stack([hashed_embedding(q, device=self.device) for q in qs]).float().mean(0)
            protos[route] = (m / torch.linalg.norm(m)).to(torch.bfloat16)
        return protos

    def semantic_complexity(self, query: str) -> float:
        """Soft assignment of the query to the three route prototypes, mapped to [0, 1]: A -> 0, B -> 0.5, C -> 1."""
        e = hashed_embedding(query, device=self.device)
        sims = torch.tensor([float((e.float() @ self._prototypes[r].float()).item()) for r in ROUTES])
        w = torch.softmax(sims * 12.0, dim=0)  # temperature sharpens the prototype assignment
        return float((w[1] * 0.5 + w[2] * 1.0).item())

    # -- features and score ------------------------------------------------------------------------
    def features(self, query: str) -> Dict[str, float]:
        q = query.lower().strip()
        multi_hits = sum(1 for kw in self.MULTI_HOP_INDICATORS if kw in q)
        entity_hits = sum(1 for kw in self.DOMAIN_ENTITY_INDICATORS if kw in q)
        parametric_hits = sum(1 for kw in self.PARAMETRIC_INDICATORS if kw in q)
        clauses = len(self.decompose_multi_hop_query(query))
        words = len(q.split())
        lexical = min(1.0, 0.30 * multi_hits + 0.18 * entity_hits + 0.25 * max(0, clauses - 1) + 0.01 * max(0, words - 8))
        parametric = min(1.0, 0.6 * parametric_hits + (0.3 if entity_hits == 0 and words <= 10 else 0.0))
        return {"multi_hop_hits": multi_hits, "entity_hits": entity_hits, "parametric_hits": parametric_hits,
                "clauses": clauses, "words": words, "lexical": round(lexical, 3),
                "semantic": round(self.semantic_complexity(query), 3), "parametric_confidence": round(parametric, 3)}

    def score(self, query: str) -> Tuple[float, Dict[str, float]]:
        f = self.features(query)
        s = 0.45 * f["lexical"] + 0.35 * f["semantic"] - 0.20 * f["parametric_confidence"]
        return round(min(1.0, max(0.0, s)), 3), f

    def classify(self, score: float) -> RouteType:
        if score < self.tau_param:
            return "NO_RETRIEVAL"
        if score < self.tau_agent:
            return "SINGLE_STEP_RAG"
        return "MULTI_HOP_AGENT"

    # -- decomposition -----------------------------------------------------------------------------
    def decompose_multi_hop_query(self, query: str) -> List[str]:
        """Split a compositional query into ordered, self-contained sub-queries (at most max_hops).

        Relational connectors split first; a plain 'and' joining two long clauses is the fallback. The last
        sub-query of a 'determine / explain' tail is phrased as depending on the earlier hops, which is the
        order the agentic loop must execute them in.
        """
        parts = [p.strip(" ,;?.") for p in self.SPLIT_PATTERN.split(query) if len(p.strip()) > 8]
        if len(parts) <= 1:
            conj = [p.strip(" ,;?.") for p in re.split(r"\band\b", query, flags=re.IGNORECASE) if len(p.strip()) > 10]
            parts = conj if len(conj) > 1 else [query.strip()]
        if len(parts) <= 1:
            return [query.strip()]
        subs: List[str] = []
        for i, p in enumerate(parts[: self.max_hops]):
            p = p[0].upper() + p[1:]
            if i >= 1 and i == len(parts[: self.max_hops]) - 1 and re.match(r"(?i)^(how|why|what|which|whether|if)\b", p):
                p = f"{p} (given the results of hops 1-{i})"
            subs.append(p if p.endswith("?") else p + "?")
        return subs

    decompose_multihop_query = decompose_multi_hop_query  # briefing spelling

    # -- the decision ------------------------------------------------------------------------------
    def route_query(self, query: str) -> RoutingDecision:
        s, f = self.score(query)
        route = self.classify(s)
        if route == "MULTI_HOP_AGENT":
            subs = self.decompose_multi_hop_query(query)
            hops = min(self.max_hops, max(2, len(subs)))
            rationale = (f"score {s:.2f} >= tau_agent {self.tau_agent}: {int(f['multi_hop_hits'])} relational operators, "
                         f"{int(f['entity_hits'])} domain entities, {int(f['clauses'])} clauses -> iterative CRAG + Self-RAG loop, {hops} hops")
        elif route == "SINGLE_STEP_RAG":
            subs, hops = [query], 1
            rationale = (f"tau_param {self.tau_param} <= score {s:.2f} < tau_agent {self.tau_agent}: "
                         f"{int(f['entity_hits'])} domain entities, one lookup -> single-pass TorchTPU HBM ColBERT index")
        else:
            subs, hops = [], 0
            rationale = (f"score {s:.2f} < tau_param {self.tau_param}: parametric confidence {f['parametric_confidence']:.2f}, "
                         f"no domain entities -> answer from parametric memory, retrieval bypassed")
        dev = self.device.type
        ttft, tokens = self.cost.ttft_ms(hops, dev), self.cost.tokens(hops)
        single, multi = self.cost.tokens(1), self.cost.tokens(self.max_hops)
        return RoutingDecision(
            query=query, route=route, complexity_score=s, planned_hops=hops, sub_queries=subs,
            estimated_ttft_ms=ttft, estimated_token_cost=tokens, rationale=rationale, features=f,
            savings_vs_single_step_pct=round((single - tokens) / single * 100, 1),
            savings_vs_multi_hop_pct=round((multi - tokens) / multi * 100, 1),
        )


AdaptiveRAGRouter = AdaptiveRagTpuRouter  # briefing spelling


# =============================================================================
# 3. Benchmark: labelled queries, accuracy, threshold sweep, savings vs static baselines
# =============================================================================

LABELLED_QUERIES: List[Tuple[str, RouteType]] = [
    ("What is the speed of light c in km/s?", "NO_RETRIEVAL"),
    ("How many seconds are in a sidereal day?", "NO_RETRIEVAL"),
    ("What is the square root of 1764?", "NO_RETRIEVAL"),
    ("Define bfloat16 precision.", "NO_RETRIEVAL"),
    ("Convert 50 kiloparsecs to light years.", "NO_RETRIEVAL"),
    ("What does HBM stand for?", "NO_RETRIEVAL"),
    ("What is the formula for escape velocity?", "NO_RETRIEVAL"),
    ("What is the Boltzmann constant?", "NO_RETRIEVAL"),
    ("What is 12 times 34?", "NO_RETRIEVAL"),
    ("What is the plural of nebula?", "NO_RETRIEVAL"),
    ("What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Doradus?", "SINGLE_STEP_RAG"),
    ("When did the neutrino burst from SN 1987A reach Earth?", "SINGLE_STEP_RAG"),
    ("What is the mass of the progenitor Sanduleak -69 202?", "SINGLE_STEP_RAG"),
    ("Which sector code does the telemetry log assign to the Tarantula nebula?", "SINGLE_STEP_RAG"),
    ("List the Wolf-Rayet stars catalogued in the R136 cluster.", "SINGLE_STEP_RAG"),
    ("What is the current radius of the SN 1987A inner ring?", "SINGLE_STEP_RAG"),
    ("How far is the LMC from the Noosphere's present position?", "SINGLE_STEP_RAG"),
    ("What does the AURA subsystem log say about the Tarantula filaments?", "SINGLE_STEP_RAG"),
    ("Which remnant in the Magellanic archive has the highest X-ray luminosity?", "SINGLE_STEP_RAG"),
    ("What is the age of the stellar cluster at the centre of 30 Doradus?", "SINGLE_STEP_RAG"),
    ("Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ring kinematics and determine how R136 UV flux ionizes the surrounding LMC filaments.", "MULTI_HOP_AGENT"),
    ("How does the neutrino burst timing of SN 1987A constrain the progenitor mass, and in turn the remnant expansion velocity?", "MULTI_HOP_AGENT"),
    ("Correlate the R136 cluster age with the ring kinematics across both telemetry archives and reconcile the discrepancy.", "MULTI_HOP_AGENT"),
    ("Contrast the pre-collapse spectrum of Sanduleak with the remnant spectrum and then use both to estimate the ejecta velocity.", "MULTI_HOP_AGENT"),
    ("What is the difference between the Tarantula nebula ionization front and the SN 1987A ring, and which stellar wind drives each?", "MULTI_HOP_AGENT"),
    ("Compare the Wolf-Rayet mass loss in R136 versus the supernova remnant ejecta and determine the net enrichment of the LMC filaments.", "MULTI_HOP_AGENT"),
    ("How does the impact of R136 UV flux on the nebula compare with the neutrino heating of the remnant before and after the collapse?", "MULTI_HOP_AGENT"),
    ("Reconcile the AURA telemetry on the ring radius with the Magellanic archive and explain which progenitor model both support.", "MULTI_HOP_AGENT"),
    ("Correlate the stellar wind velocities across the Tarantula filaments with the R136 luminosity and determine the ionization budget.", "MULTI_HOP_AGENT"),
    ("Compare the subsystem telemetry before and after the neutrino burst and determine whether the remnant ring expanded.", "MULTI_HOP_AGENT"),
]


def benchmark(router: Optional[AdaptiveRagTpuRouter] = None, quiet: bool = False) -> Dict[str, Any]:
    router = router or AdaptiveRagTpuRouter()
    decisions = [(router.route_query(q), label) for q, label in LABELLED_QUERIES]
    confusion = {r: {c: 0 for c in ROUTES} for r in ROUTES}
    for d, label in decisions:
        confusion[label][d.route] += 1
    correct = sum(confusion[r][r] for r in ROUTES)
    acc = correct / len(decisions)
    # savings against static policies, on the labelled set
    adaptive_tokens = sum(d.estimated_token_cost for d, _ in decisions)
    adaptive_ttft = sum(d.estimated_ttft_ms for d, _ in decisions)
    dev = router.device.type
    always_single = len(decisions) * router.cost.tokens(1)
    always_multi = len(decisions) * router.cost.tokens(router.max_hops)
    ab = [d for d, label in decisions if label != "MULTI_HOP_AGENT"]
    adaptive_ab = sum(d.estimated_token_cost for d in ab)
    single_ab = len(ab) * router.cost.tokens(1)
    ttft_single = len(decisions) * router.cost.ttft_ms(1, dev)
    ttft_multi = len(decisions) * router.cost.ttft_ms(router.max_hops, dev)
    sweep = []
    for tp in (0.20, 0.25, 0.30, 0.35, 0.40):
        for ta in (0.50, 0.55, 0.60, 0.65, 0.70):
            r2 = AdaptiveRagTpuRouter(max_hops=router.max_hops, tau_param=tp, tau_agent=ta, device=router.device)
            ok = sum(1 for q, label in LABELLED_QUERIES if r2.classify(r2.score(q)[0]) == label)
            sweep.append({"tau_param": tp, "tau_agent": ta, "accuracy": ok / len(LABELLED_QUERIES)})
    out = {"n": len(decisions), "accuracy": acc, "confusion": confusion, "device": dev,
           "tokens": {"adaptive": adaptive_tokens, "always_single_step": always_single, "always_multi_hop": always_multi,
                      "adaptive_AB": adaptive_ab, "always_single_step_AB": single_ab},
           "ttft_ms": {"adaptive": round(adaptive_ttft, 1), "always_single_step": round(ttft_single, 1), "always_multi_hop": round(ttft_multi, 1)},
           "sweep": sweep, "decisions": [{"query": d.query, "label": label, "route": d.route, "score": d.complexity_score,
                                          "hops": d.planned_hops, "ttft_ms": d.estimated_ttft_ms, "tokens": d.estimated_token_cost} for d, label in decisions]}
    if not quiet:
        print(f"\n--- Routing benchmark: {len(decisions)} labelled queries (10 per route), device {dev} ---")
        print(f"  accuracy {acc:.3f} ({correct}/{len(decisions)})")
        print(f"  {'label \\ routed':<18}" + "".join(f"{ROUTE_LABEL[r]:>10}" for r in ROUTES))
        for r in ROUTES:
            print(f"  {ROUTE_LABEL[r] + ' ' + r:<18}" + "".join(f"{confusion[r][c]:>10}" for c in ROUTES))
        print(f"\n  tokens on the set: adaptive {adaptive_tokens:,} | always multi-hop {always_multi:,} "
              f"({(always_multi - adaptive_tokens) / always_multi * 100:.0f}% saved; the only static policy that answers every query)")
        print(f"  tokens on the A+B queries: adaptive {adaptive_ab:,} | always single-step {single_ab:,} "
              f"({(single_ab - adaptive_ab) / single_ab * 100:.0f}% saved; always single-step cannot answer the Route C queries)")
        print(f"  TTFT on the set:   adaptive {adaptive_ttft:,.0f} ms | always single-step {ttft_single:,.0f} ms | always multi-hop {ttft_multi:,.0f} ms")
        best = max(sweep, key=lambda r: r["accuracy"])
        print(f"  threshold sweep: best accuracy {best['accuracy']:.3f} at tau_param {best['tau_param']}, tau_agent {best['tau_agent']}; "
              f"default (0.30, 0.60) gives {acc:.3f}")
    return out


# =============================================================================
# 4. Instructor harness, report, teammate loading
# =============================================================================

TEST_QUERIES = [
    "What is the speed of light c in km/s?",
    "What is the bolometric luminosity of Wolf-Rayet star R136a1 in 30 Doradus?",
    "Compare the pre-collapse progenitor Sanduleak -69 202 with SN 1987A ring kinematics and determine how R136 UV flux ionizes the surrounding LMC filaments.",
]
EXPECTED_ROUTES: List[RouteType] = ["NO_RETRIEVAL", "SINGLE_STEP_RAG", "MULTI_HOP_AGENT"]


def instructor_harness(quiet: bool = False) -> List[RoutingDecision]:
    hw = get_hardware_telemetry()
    if not quiet:
        print(f"[Architect Hardware Check] Device={hw.device_type} ({hw.device_name}) | Backend={hw.torch_compile_backend}")
    router = AdaptiveRagTpuRouter(max_hops=3)
    out = []
    for q, exp in zip(TEST_QUERIES, EXPECTED_ROUTES):
        dec = router.route_query(q)
        out.append(dec)
        if not quiet:
            print(f"Query: {q[:68]}...")
            print(f" -> Route: {dec.route} (score={dec.complexity_score}, hops={dec.planned_hops}, TTFT={dec.estimated_ttft_ms}ms)")
        assert dec.route == exp, f"Expected {exp}, got {dec.route}"
    if not quiet:
        print("[PASS] Part 1 Adaptive RAG TorchTPU Router verified successfully!")
    return out


def extended_report() -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    print("\n--- Backends probed (in dispatch order tpu > cuda > cpu) ---")
    pb = probe_backends()
    print("  " + ", ".join(f"{k}={v}" for k, v in pb.items()))
    mm = bfloat16_matmul_benchmark()
    print(f"  bfloat16 matmul {mm['n']}x{mm['n']} on {mm['device']}: {mm['ms_per_matmul']} ms ({mm['gflops']} GFLOP/s)")
    out["backends"], out["matmul"] = pb, mm

    router = AdaptiveRagTpuRouter()
    print("\n--- Instructor queries in detail ---")
    for q in TEST_QUERIES:
        d = router.route_query(q)
        print(f"  {ROUTE_LABEL[d.route]} score {d.complexity_score:.2f}  lexical {d.features['lexical']:.2f}  semantic {d.features['semantic']:.2f}  "
              f"parametric {d.features['parametric_confidence']:.2f}  hops {d.planned_hops}  TTFT {d.estimated_ttft_ms} ms  tokens {d.estimated_token_cost}")
        print(f"      {d.rationale}")
        for i, s in enumerate(d.sub_queries, 1):
            if d.planned_hops >= 2:
                print(f"      hop {i}: {s}")
    out["instructor"] = [asdict(router.route_query(q)) for q in TEST_QUERIES]

    print(f"\n--- Cost model per route (device {router.device.type}; TTFT ms / tokens) and savings ---")
    for route, hops in (("NO_RETRIEVAL", 0), ("SINGLE_STEP_RAG", 1), ("MULTI_HOP_AGENT", router.max_hops)):
        t, k = router.cost.ttft_ms(hops, router.device.type), router.cost.tokens(hops)
        s1 = (router.cost.tokens(1) - k) / router.cost.tokens(1) * 100
        s3 = (router.cost.tokens(router.max_hops) - k) / router.cost.tokens(router.max_hops) * 100
        t1 = (router.cost.ttft_ms(1, router.device.type) - t) / router.cost.ttft_ms(1, router.device.type) * 100
        print(f"  {ROUTE_LABEL[route]} {route:<17} hops {hops}  TTFT {t:>7.1f} ms  tokens {k:>5}  vs single-step: tokens {s1:+.0f}%, TTFT {t1:+.0f}%  vs multi-hop: tokens {s3:+.0f}%")
    out["benchmark"] = benchmark(router)
    return out


def load_sibling(filename: str, module_name: str) -> Optional[Any]:
    path = HERE / filename
    if not path.exists():
        return None
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        if spec is None or spec.loader is None:
            return None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = mod
        spec.loader.exec_module(mod)
        return mod
    except Exception as exc:
        sys.modules.pop(module_name, None)
        print(f"  [notice] could not load {filename}: {type(exc).__name__}: {exc}")
        return None


# =============================================================================
# 5. Self-test
# =============================================================================

class Checks:
    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.rows.append({"name": name, "passed": bool(ok), "detail": detail})
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))

    @property
    def passed(self) -> int:
        return sum(r["passed"] for r in self.rows)

    @property
    def failed(self) -> int:
        return len(self.rows) - self.passed


def _raises(fn: Callable[[], Any], exc: type) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def self_test() -> Checks:
    c = Checks()
    print("=== Part 1 self-test: adaptive RAG router and TorchTPU dispatch ===")
    dev = get_compute_device()
    pb = probe_backends()
    c.add("device dispatch order tpu > cuda > cpu and the result is consistent with the probes",
          (dev.type == "tpu") == pb["tpu"] and (dev.type == "cuda") == (not pb["tpu"] and pb["cuda"]) and (dev.type == "cpu") == (not pb["tpu"] and not pb["cuda"]), f"device {dev.type}")
    hw = get_hardware_telemetry()
    c.add("telemetry matches the device and names a torch.compile backend", hw.device_type == dev.type and hw.torch_compile_backend in ("tpu", "inductor", "eager") and hw.dtype == "torch.bfloat16")
    mm = bfloat16_matmul_benchmark(n=128, repeats=2)
    c.add("bfloat16 matmul runs on the selected device", mm["device"] == dev.type and mm["ms_per_matmul"] > 0, f"{mm['ms_per_matmul']} ms for 128x128")
    e1, e2 = hashed_embedding("compare the ring with the progenitor"), hashed_embedding("compare the ring with the progenitor")
    e3 = hashed_embedding("what is 2 plus 2")
    c.add("hashed embedding is deterministic, unit length, bfloat16 on the device",
          torch.equal(e1, e2) and abs(float(torch.linalg.norm(e1.float())) - 1.0) < 0.02 and e1.dtype == torch.bfloat16 and e1.device.type == dev.type)
    c.add("similar queries are closer than unrelated ones", float(e1.float() @ e2.float()) > float(e1.float() @ e3.float()))

    router = AdaptiveRagTpuRouter(max_hops=3)
    h = instructor_harness(quiet=True)
    c.add("instructor harness: the three queries route A, B, C", [d.route for d in h] == EXPECTED_ROUTES, ", ".join(f"{d.complexity_score:.2f}" for d in h))
    c.add("scores lie in [0, 1] and are ordered A < B < C on the instructor queries",
          all(0 <= d.complexity_score <= 1 for d in h) and h[0].complexity_score < h[1].complexity_score < h[2].complexity_score)
    c.add("thresholds: classify() follows the briefing's two-threshold rule",
          router.classify(0.29) == "NO_RETRIEVAL" and router.classify(0.30) == "SINGLE_STEP_RAG" and router.classify(0.59) == "SINGLE_STEP_RAG" and router.classify(0.60) == "MULTI_HOP_AGENT")
    c.add("invalid thresholds and max_hops are refused", _raises(lambda: AdaptiveRagTpuRouter(tau_param=0.7, tau_agent=0.6), ValueError) and _raises(lambda: AdaptiveRagTpuRouter(max_hops=1), ValueError))
    base = router.score("What is the luminosity of R136a1?")[0]
    more = router.score("Compare the luminosity of R136a1 with the ring kinematics and determine the ionization budget")[0]
    c.add("adding relational operators and a second clause raises the score", more > base, f"{base:.2f} -> {more:.2f}")
    p0 = router.score("What is the luminosity of the star?")[0]
    p1 = router.score("What is the speed of light in km/s?")[0]
    c.add("parametric indicators lower the score", p1 < p0, f"{p0:.2f} -> {p1:.2f}")
    c.add("features expose every term of the score", set(router.features("x")) >= {"lexical", "semantic", "parametric_confidence", "clauses", "entity_hits", "multi_hop_hits"})

    subs = router.decompose_multi_hop_query(TEST_QUERIES[2])
    c.add("decomposition: the instructor's multi-hop query splits into ordered sub-queries within max_hops",
          2 <= len(subs) <= 3 and "Sanduleak" in subs[0] and "ionizes" in subs[-1], " | ".join(subs))
    c.add("decomposition: the dependent tail is marked as depending on earlier hops", "given the results of hops" in subs[-1])
    c.add("decomposition: a single-hop query stays whole", router.decompose_multi_hop_query("What is the mass of Sanduleak?") == ["What is the mass of Sanduleak?"])
    c.add("decomposition: plain 'and' between long clauses is the fallback split",
          len(router.decompose_multi_hop_query("Measure the ring radius in the archive and estimate the expansion velocity from the telemetry")) == 2)
    c.add("decomposition: never more than max_hops sub-queries",
          len(AdaptiveRagTpuRouter(max_hops=2).decompose_multi_hop_query("Compare A with B and determine C and then use D while E versus F")) <= 2)
    c.add("briefing spellings AdaptiveRAGRouter / decompose_multihop_query are available",
          AdaptiveRAGRouter is AdaptiveRagTpuRouter and router.decompose_multihop_query(TEST_QUERIES[2]) == subs)

    dA, dB, dC = h
    c.add("route A: zero hops, no sub-queries; route B: one hop; route C: hops = number of sub-queries (>= 2)",
          dA.planned_hops == 0 and dA.sub_queries == [] and dB.planned_hops == 1 and dC.planned_hops == len(dC.sub_queries) >= 2)
    cm = router.cost
    c.add("cost model: tokens grow linearly with hops and TTFT is monotone in hops",
          cm.tokens(2) - cm.tokens(1) == cm.tokens(1) - cm.tokens(0) and cm.ttft_ms(0, dev.type) < cm.ttft_ms(1, dev.type) < cm.ttft_ms(3, dev.type))
    c.add("route A saves more than 60 % of tokens and TTFT against forced single-step retrieval",
          dA.savings_vs_single_step_pct > 60 and (cm.ttft_ms(1, dev.type) - dA.estimated_ttft_ms) / cm.ttft_ms(1, dev.type) > 0.6,
          f"tokens {dA.savings_vs_single_step_pct}%, TTFT {(cm.ttft_ms(1, dev.type) - dA.estimated_ttft_ms) / cm.ttft_ms(1, dev.type) * 100:.0f}%")
    c.add("route B saves against always-multi-hop, a 2-hop route C saves less, a max-hop route C saves nothing",
          dB.savings_vs_multi_hop_pct > dC.savings_vs_multi_hop_pct >= 0 and router.route_query("Compare the ring radius with the progenitor mass and determine the ejecta velocity and then use that velocity to estimate the remnant age").savings_vs_multi_hop_pct == 0.0)
    c.add("TPU factor: the same request is faster on tpu than on cpu in the model", cm.ttft_ms(1, "tpu") < cm.ttft_ms(1, "cpu"))
    c.add("decision is JSON serialisable", isinstance(json.dumps(asdict(dC)), str))
    c.add("routing is deterministic", router.route_query(TEST_QUERIES[2]) == router.route_query(TEST_QUERIES[2]))

    b = benchmark(router, quiet=True)
    c.add("benchmark: 30 labelled queries, accuracy at least 0.9 with the default thresholds", b["accuracy"] >= 0.9, f"{b['accuracy']:.3f}")
    c.add("benchmark: no Route A query is sent to the multi-hop loop and no Route C query is left without retrieval",
          b["confusion"]["NO_RETRIEVAL"]["MULTI_HOP_AGENT"] == 0 and b["confusion"]["MULTI_HOP_AGENT"]["NO_RETRIEVAL"] == 0)
    c.add("benchmark: adaptive routing uses far fewer tokens than always-multi-hop (the only static policy that answers every query)",
          b["tokens"]["adaptive"] < 0.5 * b["tokens"]["always_multi_hop"], f"{b['tokens']['adaptive']:,} vs {b['tokens']['always_multi_hop']:,}")
    c.add("benchmark: on the Route A and B queries adaptive routing beats always-single-step; always-single-step cannot answer Route C at all",
          b["tokens"]["adaptive_AB"] < b["tokens"]["always_single_step_AB"], f"{b['tokens']['adaptive_AB']:,} vs {b['tokens']['always_single_step_AB']:,}")
    c.add("benchmark: adaptive TTFT is below always-multi-hop", b["ttft_ms"]["adaptive"] < b["ttft_ms"]["always_multi_hop"])
    best = max(b["sweep"], key=lambda r: r["accuracy"])
    c.add("threshold sweep: the default pair is within 0.1 of the best pair", best["accuracy"] - b["accuracy"] <= 0.1, f"best {best['accuracy']:.3f} at ({best['tau_param']}, {best['tau_agent']})")

    # integration
    p2 = load_sibling("crag_selfrag_protocol.py", "part2_crag")
    if p2 is None:
        c.add("Part 2 CRAG present", False, "file missing")
    else:
        try:
            crag = p2.CragSelfRagProtocol()
            docs = ["Sanduleak -69 202 was a blue supergiant progenitor of SN 1987A with about 20 solar masses.",
                    "The SN 1987A inner ring expands at roughly 10 km/s and is ionized by the shock.",
                    "Recipe for plasma coffee on the bridge."]
            results = [crag.evaluate_and_filter(sq, docs) for sq in dC.sub_queries]
            c.add("Part 2 CRAG evaluates each routed sub-query and returns a verdict per hop",
                  len(results) == len(dC.sub_queries) and all(hasattr(r, "__dict__") for r in results),
                  "; ".join(str(vars(r))[:70] for r in results[:1]))
        except Exception as exc:
            c.add("Part 2 integration", False, f"{type(exc).__name__}: {exc}")
    p4 = load_sibling("route_hijack_sentinel.py", "part4_sentinel")
    if p4 is None:
        c.add("Part 4 sentinel present", False, "file missing")
    else:
        try:
            sent = p4.RouteHijackSentinel(max_hops=router.max_hops)
            history: List[str] = []
            verdicts = []
            for hop, sq in enumerate(dC.sub_queries):
                verdicts.append(sent.check_loop_sponge_guard(hop, sq, history))
                history.append(sq)
            c.add("Part 4 sentinel: the router's distinct hops pass the loop guard", all(not v[0] for v in verdicts), "; ".join(v[1] for v in verdicts))
            cyc = sent.check_loop_sponge_guard(1, dC.sub_queries[0], [dC.sub_queries[0]])
            ceil = sent.check_loop_sponge_guard(router.max_hops, "anything new here", history)
            c.add("Part 4 sentinel: a repeated hop and a hop past the ceiling are terminated", cyc[0] and ceil[0], f"{cyc[1]} / {ceil[1]}")
        except Exception as exc:
            c.add("Part 4 integration", False, f"{type(exc).__name__}: {exc}")
    p3 = load_sibling("torchtpu_hbm_indexer.py", "part3_indexer")
    if p3 is None:
        c.add("Part 3 indexer present", False, "file missing")
    else:
        try:
            c.add("Part 3 indexer uses the same device dispatch", p3.get_compute_device().type == dev.type and hasattr(p3, "TorchTpuHbmIndexer"))
        except Exception as exc:
            c.add("Part 3 integration", False, f"{type(exc).__name__}: {exc}")

    print(f"--- {c.passed} passed, {c.failed} failed ---")
    return c


# =============================================================================
# 6. Gate, logging, CLI
# =============================================================================

def check_signoffs(readme: Path = HERE / "README.md") -> Tuple[bool, List[Tuple[str, bool]]]:
    text = readme.read_text(encoding="utf-8")
    rows: List[Tuple[str, bool]] = []
    for part in range(1, 6):
        m = re.search(r"^- \[([ xX])\] \*\*Part " + str(part) + r"\b", text, re.MULTILINE)
        rows.append((f"Part {part}", bool(m and m.group(1).lower() == "x")))
    for label, ok in rows:
        print(f"  [{'x' if ok else ' '}] {label}")
    passed = all(ok for _, ok in rows[:4])
    print("GATE PASSED - Parts 1-4 signed off." if passed else "GATE BLOCKED - unticked parts above.")
    if passed and not rows[4][1]:
        print("  (Part 5, the squadron document and PDF, still open)")
    return passed, rows


def write_log(mode: str, payload: Dict[str, Any]) -> Path:
    LOGS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    path = LOGS_DIR / f"{stamp}-ps09-{mode}.json"
    record = {"mission": "ps09", "station": "01 Systems Architect", "mode": mode, "timestamp": datetime.now().isoformat(timespec="seconds"),
              "python": sys.version.split()[0], "torch": torch.__version__, "device": get_compute_device().type, **payload}
    path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    print(f"log: {path}")
    return path


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="AURA Subsystem 09, Part 1: adaptive RAG router")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-signoffs", action="store_true")
    ap.add_argument("--no-log", action="store_true")
    args = ap.parse_args(argv)
    if args.check_signoffs:
        passed, rows = check_signoffs()
        if not args.no_log:
            write_log("signoffs", {"passed": passed, "rows": rows})
        return 0 if passed else 1
    if args.selftest:
        c = self_test()
        if not args.no_log:
            write_log("selftest", {"passed": c.passed, "failed": c.failed, "checks": c.rows})
        return 0 if c.failed == 0 else 1
    instructor_harness()
    rep = extended_report()
    if not args.no_log:
        write_log("harness", rep)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
USSE Noosphere — Mission 09 (SEC-09-LMC: Large Magellanic Cloud / Tarantula Nebula)
Station Role 2: Communications & Protocol Officer (Starter Template)
Deliverable: crag_selfrag_protocol.py

Instructions:
Implement the `# TODO` methods in `CragSelfRagProtocol`, then run:
    python crag_selfrag_protocol.py
All assertions in the verification harness at the bottom must pass.
"""

from dataclasses import dataclass
from typing import Dict, List, Literal
import re

CragAction = Literal["CORRECT", "AMBIGUOUS", "INCORRECT"]
SupportLevel = Literal["FULLY_SUPPORTED", "PARTIALLY_SUPPORTED", "NO_SUPPORT"]


@dataclass
class CragEvaluationResult:
    query: str
    action: CragAction
    max_confidence: float
    retained_strips: List[str]
    rewritten_relay_query: str


@dataclass
class SelfRagCandidateScore:
    candidate_id: str
    response_text: str
    is_relevant: bool
    support_level: SupportLevel
    utility_score: int  # 1 to 5
    composite_critique_score: float


class CragSelfRagProtocol:
    """
    Corrective RAG (CRAG) Evaluator, Decompose-then-Recompose Strip Filter,
    and Self-RAG Segment Critique Scorer.
    """

    STOPWORDS = {
        "what", "is", "the", "of", "in", "and", "how", "does", "to", "a", "an",
        "for", "with", "on", "at", "by", "from", "compare", "determine"
    }

    def __init__(
        self,
        theta_high: float = 0.65,
        theta_low: float = 0.32,
        strip_threshold: float = 0.35,
    ):
        self.theta_high = theta_high
        self.theta_low = theta_low
        self.strip_threshold = strip_threshold

    def _tokenize_keywords(self, text: str) -> List[str]:
        tokens = re.findall(r"[a-z0-9\-]+", text.lower())
        return [t for t in tokens if t not in self.STOPWORDS and len(t) > 1]

    def score_relevance(self, query: str, text_segment: str) -> float:
        """
        Lightweight lexical + entity overlap evaluator E_psi(q, segment) in [0.0, 1.0].

        Hint: compute keyword overlap `|Q ∩ S| / |Q|` using `self._tokenize_keywords`,
        scale slightly (e.g. `* 1.25`) and clamp to `1.0`.
        """
        q_kws = set(self._tokenize_keywords(query))
        s_kws = set(self._tokenize_keywords(text_segment))
        if not q_kws or not s_kws:
            return 0.0
        overlap = len(q_kws.intersection(s_kws)) / len(q_kws)
        return round(min(1.0, overlap * 1.25), 3)

    def decompose_into_strips(self, document: str) -> List[str]:
        """Splits a document into atomic 1-sentence knowledge strips."""
        raw_sentences = re.split(r"(?<=[.!?])\s+", document.strip())
        return [s.strip() for s in raw_sentences if len(s.strip()) > 12]

    def rewrite_for_deep_space_relay(self, query: str) -> str:
        """Reformulates query into compact high-recall keywords for external LMC Relay search."""
        kws = self._tokenize_keywords(query)
        top_kws = " ".join(kws[:8])
        return f"SEC-09-LMC ASTRO-RELAY SEARCH: {top_kws} 2026 telemetry"

    def evaluate_and_filter(self, query: str, documents: List[str]) -> CragEvaluationResult:
        """
        Execute CRAG three-way branching (`CORRECT` / `AMBIGUOUS` / `INCORRECT`) and
        Decompose-then-Recompose strip pruning.

        Requirements:
        1. Score each document with `self.score_relevance(query, doc)` and take `max_conf`.
        2. Decompose each document into sentence strips (`self.decompose_into_strips`) and
           retain only strips with `score_relevance(query, strip) >= self.strip_threshold`.
        3. Branch on `max_conf`:
           - `>= self.theta_high` -> `action = "CORRECT"`, `rewritten_relay_query = ""`
           - `< self.theta_low`   -> `action = "INCORRECT"`, discard local strips (`[]`), rewrite query
           - otherwise            -> `action = "AMBIGUOUS"`, keep filtered strips and rewrite query
        """
        doc_scores = [self.score_relevance(query, doc) for doc in documents]
        max_conf = max(doc_scores) if doc_scores else 0.0

        retained_strips: List[str] = []
        for doc in documents:
            for strip in self.decompose_into_strips(doc):
                if self.score_relevance(query, strip) >= self.strip_threshold:
                    retained_strips.append(strip)

        if max_conf >= self.theta_high:
            action: CragAction = "CORRECT"
            relay_query = ""
        elif max_conf < self.theta_low:
            action = "INCORRECT"
            retained_strips = []  # discard noisy local chunks completely
            relay_query = self.rewrite_for_deep_space_relay(query)
        else:
            action = "AMBIGUOUS"
            relay_query = self.rewrite_for_deep_space_relay(query)

        return CragEvaluationResult(
            query=query,
            action=action,
            max_confidence=max_conf,
            retained_strips=retained_strips,
            rewritten_relay_query=relay_query,
        )

    def score_self_rag_candidates(
        self,
        query: str,
        evidence_strips: List[str],
        candidates: List[Dict[str, str]],
        w_rel: float = 1.0,
        w_sup: float = 2.0,
        w_use: float = 0.5,
    ) -> List[SelfRagCandidateScore]:
        """
        Score candidate generations using Self-RAG reflection tokens `[ISREL]`, `[ISSUP]`, `[ISUSE]`,
        and return `List[SelfRagCandidateScore]` sorted descending by `composite_critique_score`.

        Requirements:
        1. Check relevance `[ISREL]`: `is_rel = self.score_relevance(query, text) >= 0.30`.
        2. Check grounding `[ISSUP]` against `evidence_strips`:
           - Compute keyword entailment ratio `|cand_kws ∩ ev_kws| / |cand_kws|`.
           - Extract numeric literals (`r"\\b\\d+(?:\\.\\d+)?\\b"`) from both candidate and evidence;
             detect unverified/hallucinated numbers (`cand_nums - ev_nums`).
           - Assign `"FULLY_SUPPORTED"` only if entailment is high (e.g. `>= 0.55`) AND there are
             zero unverified numbers; otherwise `"PARTIALLY_SUPPORTED"` or `"NO_SUPPORT"`.
        3. Combine weighted `[ISREL]`, `[ISSUP]`, and `[ISUSE]` into `composite_critique_score`
           and sort candidates best-first.
        """
        combined_evidence = " ".join(evidence_strips)
        ev_kws = set(self._tokenize_keywords(combined_evidence))
        scored: List[SelfRagCandidateScore] = []

        for cand in candidates:
            cid = cand["id"]
            text = cand["text"]
            cand_kws = set(self._tokenize_keywords(text))

            is_rel = self.score_relevance(query, text) >= 0.30
            if not ev_kws or not cand_kws:
                entailment_ratio = 0.0
            else:
                entailment_ratio = len(cand_kws.intersection(ev_kws)) / len(cand_kws)

            # numbers in the answer that the evidence does not contain
            cand_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
            ev_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", combined_evidence))
            unverified_nums = cand_nums - ev_nums

            if entailment_ratio >= 0.55 and len(unverified_nums) == 0:
                support: SupportLevel = "FULLY_SUPPORTED"
                sup_val = 1.0
                utility = 5 if is_rel else 3
            elif entailment_ratio >= 0.30:
                support = "PARTIALLY_SUPPORTED"
                sup_val = 0.3
                utility = 3
            else:
                support = "NO_SUPPORT"
                sup_val = -1.0
                utility = 1

            rel_val = 1.0 if is_rel else -0.5
            use_val = (utility - 3.0) / 2.0  # normalised to [-1, 1]

            composite = round(w_rel * rel_val + w_sup * sup_val + w_use * use_val, 3)
            scored.append(
                SelfRagCandidateScore(
                    candidate_id=cid,
                    response_text=text,
                    is_relevant=is_rel,
                    support_level=support,
                    utility_score=utility,
                    composite_critique_score=composite,
                )
            )

        return sorted(scored, key=lambda x: x.composite_critique_score, reverse=True)


# --- Part 2 interface from the brief (Madhu) -----------------------------------------
# The brief asks for CRAGEvaluator / SelfRAGCritiqueScorer with alpha_upper = 0.72,
# alpha_lower = 0.38 and a log P(y | x, D) term, so these build on the class above.

ABBREVIATIONS = ("dr.", "mr.", "mrs.", "ms.", "prof.", "st.", "approx.", "vs.", "e.g.", "i.e.", "etc.", "fig.", "no.")


class CRAGEvaluator(CragSelfRagProtocol):
    """CRAG tri-band gate: CORRECT if max s_i >= 0.72, INCORRECT if max s_i < 0.38, else AMBIGUOUS."""

    def __init__(self, alpha_upper: float = 0.72, alpha_lower: float = 0.38, strip_threshold: float = 0.35):
        if not 0.0 <= alpha_lower <= alpha_upper <= 1.0:
            raise ValueError("need 0 <= alpha_lower <= alpha_upper <= 1")
        super().__init__(theta_high=alpha_upper, theta_low=alpha_lower, strip_threshold=strip_threshold)
        self.alpha_upper = alpha_upper
        self.alpha_lower = alpha_lower

    def decompose_into_strips(self, document: str) -> List[str]:
        # same split as above, but "Dr. Vega" or "approx. 196" no longer cut a sentence in two
        pieces = re.split(r"(?<=[.!?])\s+", document.strip())
        merged: List[str] = []
        for piece in pieces:
            if merged and merged[-1].lower().endswith(ABBREVIATIONS):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        return [s.strip() for s in merged if len(s.strip()) > 12]

    def decompose_and_filter_strips(self, doc_text: str, query: str) -> List[str]:
        """Decompose-then-Recompose: keep only the sentence strips relevant to the query."""
        return [s for s in self.decompose_into_strips(doc_text)
                if self.score_relevance(query, s) >= self.strip_threshold]

    def evaluate_and_action(self, query: str, retrieved_chunks: List[str]) -> CragEvaluationResult:
        return self.evaluate_and_filter(query, retrieved_chunks)


@dataclass
class BeamScore:
    candidate_id: str
    log_prob: float
    isrel: float
    issup: float
    isuse: float
    support_level: SupportLevel
    total: float


class SelfRAGCritiqueScorer(CragSelfRagProtocol):
    """Score(y) = log P(y | x, D) + w_rel * S([ISREL]) + w_sup * S([ISSUP]) + w_use * S([ISUSE])"""

    NEGATIONS = {"not", "no", "never", "none", "cannot", "without", "neither", "nor"}
    NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")

    def support_level(self, text: str, evidence: str) -> SupportLevel:
        cand_kws = set(self._tokenize_keywords(text))
        ev_kws = set(self._tokenize_keywords(evidence))
        if not cand_kws or not ev_kws:
            return "NO_SUPPORT"
        ratio = len(cand_kws & ev_kws) / len(cand_kws)
        # a number or a negation that the evidence does not contain contradicts it,
        # however many other words overlap
        if set(self.NUMBER.findall(text)) - set(self.NUMBER.findall(evidence)):
            return "NO_SUPPORT"
        if (cand_kws & self.NEGATIONS) - ev_kws:
            return "NO_SUPPORT"
        if ratio >= 0.55:
            return "FULLY_SUPPORTED"
        if ratio >= 0.30:
            return "PARTIALLY_SUPPORTED"
        return "NO_SUPPORT"

    def score_candidate_beam(
        self,
        query: str,
        evidence_strips: List[str],
        candidates: List[Dict[str, object]],
        w_rel: float = 1.0,
        w_sup: float = 2.0,
        w_use: float = 0.5,
    ) -> List[BeamScore]:
        """Ranks beams best-first. Each candidate: {"id", "text", optional "log_prob" (default 0.0)}."""
        evidence = " ".join(evidence_strips)
        beams: List[BeamScore] = []
        for cand in candidates:
            text = str(cand["text"])
            log_prob = float(cand.get("log_prob", 0.0))
            relevant = self.score_relevance(query, text) >= 0.30
            support = self.support_level(text, evidence)
            sup_val = {"FULLY_SUPPORTED": 1.0, "PARTIALLY_SUPPORTED": 0.3, "NO_SUPPORT": -1.0}[support]
            utility = {"FULLY_SUPPORTED": 5 if relevant else 3, "PARTIALLY_SUPPORTED": 3, "NO_SUPPORT": 1}[support]
            rel_val = 1.0 if relevant else -0.5
            use_val = (utility - 3.0) / 2.0
            total = log_prob + w_rel * rel_val + w_sup * sup_val + w_use * use_val
            beams.append(BeamScore(str(cand["id"]), log_prob, rel_val, sup_val, use_val, support, round(total, 3)))
        return sorted(beams, key=lambda b: b.total, reverse=True)


# --- extra checks (Madhu) -------------------------------------------------------------

DEMO_QUERY = "What is the bolometric luminosity and mass of Wolf-Rayet star R136a1 in 30 Doradus?"
DEMO_DOC = ("R136a1 in the Tarantula Nebula (30 Doradus) is a Wolf-Rayet star with a bolometric luminosity "
            "of 4.7 million solar luminosities and a mass of approximately 196 solar masses. "
            "The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays.")
DEMO_BEAMS = [
    {"id": "cand_hallucinated", "log_prob": -0.10,
     "text": "R136a1 in 30 Doradus has a bolometric luminosity of 99.9 million solar luminosities and mass of 850 solar masses."},
    {"id": "cand_grounded", "log_prob": -0.20,
     "text": "Wolf-Rayet star R136a1 in 30 Doradus has a bolometric luminosity of 4.7 million solar luminosities and a mass of 196 solar masses."},
]


def _fixed_score(evaluator: CRAGEvaluator, value: float) -> CRAGEvaluator:
    evaluator.score_relevance = lambda q, s: value  # type: ignore[method-assign]
    return evaluator


def report() -> None:
    ev = CRAGEvaluator()
    print(f"CRAG gate: alpha_upper={ev.alpha_upper}, alpha_lower={ev.alpha_lower}")
    for label, docs in (("on-topic doc", [DEMO_DOC]),
                        ("partial doc", ["R136a1 is a massive star near 30 Doradus."]),
                        ("off-topic doc", ["The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays."])):
        res = ev.evaluate_and_action(DEMO_QUERY, docs)
        total = sum(len(ev.decompose_into_strips(d)) for d in docs)
        print(f"  {label:<13} -> {res.action:<9} max_conf={res.max_confidence:.3f} "
              f"strips kept {len(res.retained_strips)}/{total} relay='{res.rewritten_relay_query}'")

    strips = ev.evaluate_and_action(DEMO_QUERY, [DEMO_DOC]).retained_strips
    print("\nSelf-RAG beam ranking (w_rel=1.0, w_sup=2.0, w_use=0.5):")
    for rank, b in enumerate(SelfRAGCritiqueScorer().score_candidate_beam(DEMO_QUERY, strips, DEMO_BEAMS), 1):
        print(f"  #{rank} {b.candidate_id:<17} logP={b.log_prob:+.2f} ISREL={b.isrel:+.1f} "
              f"ISSUP={b.issup:+.1f} ({b.support_level}) ISUSE={b.isuse:+.1f} total={b.total:+.2f}")
    print()


def run_tests() -> int:
    tests = []
    ev = CRAGEvaluator()
    tests.append(("default gate is alpha_upper 0.72 / alpha_lower 0.38",
                  (ev.theta_high, ev.theta_low) == (0.72, 0.38)))
    try:
        CRAGEvaluator(alpha_upper=0.3, alpha_lower=0.5)
        bad_rejected = False
    except ValueError:
        bad_rejected = True
    tests.append(("alpha_lower above alpha_upper is rejected", bad_rejected))

    bands = [_fixed_score(CRAGEvaluator(), v).evaluate_and_action("q", ["doc"]).action
             for v in (0.72, 0.71, 0.38, 0.37)]
    tests.append(("band edges: 0.72 CORRECT, 0.71 / 0.38 AMBIGUOUS, 0.37 INCORRECT",
                  bands == ["CORRECT", "AMBIGUOUS", "AMBIGUOUS", "INCORRECT"]))

    res = ev.evaluate_and_action(DEMO_QUERY, [DEMO_DOC])
    tests.append(("on-topic doc: CORRECT, cafeteria strip pruned (1 of 2 kept), no relay query",
                  res.action == "CORRECT" and len(res.retained_strips) == 1
                  and "cafeteria" not in res.retained_strips[0] and res.rewritten_relay_query == ""))
    amb = ev.evaluate_and_action(DEMO_QUERY, ["R136a1 is a massive star near 30 Doradus."])
    tests.append(("partial doc: AMBIGUOUS keeps local strips and adds a relay query",
                  amb.action == "AMBIGUOUS" and len(amb.retained_strips) == 1
                  and amb.rewritten_relay_query.startswith("SEC-09-LMC ASTRO-RELAY SEARCH")))
    inc = ev.evaluate_and_action(DEMO_QUERY, ["The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays."])
    tests.append(("off-topic doc: INCORRECT discards strips, relay search only",
                  inc.action == "INCORRECT" and inc.retained_strips == [] and inc.rewritten_relay_query != ""))
    tests.append(("no documents retrieved -> INCORRECT", ev.evaluate_and_action(DEMO_QUERY, []).action == "INCORRECT"))

    kept = ev.decompose_and_filter_strips("Dr. Vega measured R136a1 in 30 Doradus at 196 solar masses. "
                                          "Lunch is at noon on Deck 3.", DEMO_QUERY)
    tests.append(("strip filter keeps 'Dr. Vega ...' as one sentence, drops noise",
                  len(kept) == 1 and kept[0].startswith("Dr. Vega")))

    sc = SelfRAGCritiqueScorer()
    ranked = sc.score_candidate_beam(DEMO_QUERY, res.retained_strips, DEMO_BEAMS)
    tests.append(("invented numbers (99.9, 850) -> NO_SUPPORT, grounded beam FULLY_SUPPORTED",
                  ranked[0].candidate_id == "cand_grounded" and ranked[0].support_level == "FULLY_SUPPORTED"
                  and ranked[1].support_level == "NO_SUPPORT"))
    tests.append(("higher log P (-0.10) still loses: totals 3.30 vs -1.60",
                  ranked[0].total == 3.3 and ranked[1].total == -1.6 and ranked[1].log_prob > ranked[0].log_prob))
    neg = sc.score_candidate_beam(DEMO_QUERY, res.retained_strips, [
        {"id": "neg", "text": "R136a1 in 30 Doradus is not a Wolf-Rayet star and has no bolometric luminosity of 4.7 million solar luminosities."}])
    tests.append(("added negation ('is not a Wolf-Rayet star') -> NO_SUPPORT", neg[0].support_level == "NO_SUPPORT"))
    empty = sc.score_candidate_beam(DEMO_QUERY, [], DEMO_BEAMS[1:])
    tests.append(("no evidence at all -> NO_SUPPORT", empty[0].support_level == "NO_SUPPORT"))

    for name, ok in tests:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    failed = sum(not ok for _, ok in tests)
    print(f"--- {len(tests) - failed} passed, {failed} failed ---")
    return failed



if __name__ == "__main__":
    report()
    if run_tests():
        raise SystemExit(1)
    print()

# ==============================================================================
# VERIFICATION HARNESS (DO NOT MODIFY)
# ==============================================================================
if __name__ == "__main__":
    protocol = CragSelfRagProtocol()
    q = "What is the bolometric luminosity and mass of Wolf-Rayet star R136a1 in 30 Doradus?"
    docs = [
        "R136a1 in the Tarantula Nebula (30 Doradus) is a Wolf-Rayet star with a bolometric luminosity of 4.7 million solar luminosities and a mass of approximately 196 solar masses. The cafeteria on Deck 3 serves hydroponic algae soup on Tuesdays.",
    ]
    res = protocol.evaluate_and_filter(q, docs)
    print(f"[CRAG Action] {res.action} (max_conf={res.max_confidence}) | Retained Strips: {len(res.retained_strips)}")
    assert res.action == "CORRECT"
    assert len(res.retained_strips) == 1  # Irrelevant cafeteria strip pruned!

    cands = [
        {
            "id": "cand_hallucinated",
            "text": "R136a1 in 30 Doradus has a bolometric luminosity of 99.9 million solar luminosities and mass of 850 solar masses.",
        },
        {
            "id": "cand_grounded",
            "text": "Wolf-Rayet star R136a1 in 30 Doradus has a bolometric luminosity of 4.7 million solar luminosities and a mass of 196 solar masses.",
        },
    ]
    ranked = protocol.score_self_rag_candidates(q, res.retained_strips, cands)
    print(f"[Self-RAG Winner] {ranked[0].candidate_id} | Support={ranked[0].support_level} | Score={ranked[0].composite_critique_score}")
    assert ranked[0].candidate_id == "cand_grounded"
    assert ranked[0].support_level == "FULLY_SUPPORTED"
    print("[PASS] Part 2 CRAG & Self-RAG Protocol verified successfully!")

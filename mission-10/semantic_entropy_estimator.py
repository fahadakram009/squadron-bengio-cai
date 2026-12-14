#!/usr/bin/env python3
"""
Mission 10 - Part 3: Data & Payload Specialist
Bidirectional NLI clustering & Discrete Semantic Entropy (Farquhar et al., Nature 2024).

Standard library only.  The NLI judge is a deterministic, rule-based simulator so the
module is reproducible offline; `check_bidirectional_entailment` is the single seam where a
real NLI model (e.g. DeBERTa-MNLI) can be plugged in via `SemanticEntropyEstimator(nli=...)`.

    P(C_k | x) = sum_{s_i in C_k} exp(l_i) / sum_j exp(l_j)
    SE(x)      = - sum_k P(C_k | x) ln P(C_k | x)
    abstain  <=>  SE(x) >= tau_SE = 0.85 nats

Run:
    python semantic_entropy_estimator.py              # demo + comparison table
    python semantic_entropy_estimator.py --selftest   # assertions
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Iterable, Sequence

TAU_SE = 0.85                      # nats
ABSTAIN = "ABSTAIN_EPISTEMIC_UNCERTAINTY"
ANSWER = "ANSWER"

# ----------------------------------------------------------------------------- lexicon
STOPWORDS = frozenset("""a an the is are was were be been being of to for in on at by with and or it its this that
these those as from then so we our you your i there here will shall should would can could may might do does did
has have had which what set""".split())
NEGATIONS = frozenset({"not", "no", "never", "cannot", "cant", "isnt", "arent", "wont", "dont", "doesnt",
                       "didnt", "without", "neither", "nor", "unable", "impossible", "none"})
# canonicalisation of harmless paraphrase vocabulary
SYNONYMS = {
    "trajectory": "course", "heading": "course", "route": "course", "path": "course", "bearing": "course",
    "vessel": "ship", "starship": "ship", "craft": "ship",
    "jump": "warp", "translate": "warp",
    "coordinates": "coordinate", "location": "coordinate", "position": "coordinate",
    "approximately": "about", "roughly": "about", "around": "about", "approx": "about",
    "correct": "right", "valid": "right", "proper": "right",
    "begin": "start", "commence": "start", "initiate": "start",
    "recommended": "advise", "advised": "advise", "suggest": "advise", "suggested": "advise",
    "ly": "lightyear", "lightyears": "lightyear",
}
# if one text contains a and the other b (and not both) they contradict
ANTONYMS = [("increase", "decrease"), ("accelerate", "decelerate"), ("port", "starboard"),
            ("north", "south"), ("east", "west"), ("up", "down"), ("open", "closed"),
            ("safe", "unsafe"), ("enter", "exit"), ("toward", "away"), ("inbound", "outbound"),
            ("stable", "unstable"), ("engage", "disengage"), ("positive", "negative"),
            ("before", "after"), ("higher", "lower"), ("more", "less"), ("true", "false")]
# negative lexical forms are rewritten to base word + negation, so "unsafe" == "not safe"
NEG_FORMS = {"unsafe": "safe", "unstable": "stable", "disengage": "engage", "invalid": "valid",
             "incorrect": "correct", "disable": "enable", "impossible": "possible"}
_ANT = {}
for _a, _b in ANTONYMS:
    _ANT[_a] = _b
    _ANT[_b] = _a

_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)?")
_WORD_RE = re.compile(r"[a-z]+")


def _stem(w: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if len(w) > len(suf) + 2 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def _norm_number(tok: str) -> str:
    v = float(tok.replace(",", "."))
    return str(int(v)) if v == int(v) else repr(v)


@dataclass(frozen=True)
class Analysis:
    numbers: frozenset
    content: frozenset
    negated: bool          # negation-word parity (odd = negated)
    raw_tokens: frozenset  # unstemmed lowercase words (for antonym lookup)


def analyse(text: str) -> Analysis:
    t = text.lower().replace("n't", "nt")
    nums = frozenset(_norm_number(n) for n in _NUM_RE.findall(t))
    words = _WORD_RE.findall(_NUM_RE.sub(" ", t))
    flips = sum(1 for w in words if w in NEG_FORMS)
    words = [NEG_FORMS.get(w, w) for w in words]       # "unsafe" -> "safe" + one negation
    neg = (sum(1 for w in words if w in NEGATIONS) + flips) % 2 == 1
    content = set()
    for w in words:
        if w in STOPWORDS or w in NEGATIONS:
            continue
        w = SYNONYMS.get(w, w)
        content.add(SYNONYMS.get(_stem(w), _stem(w)))
    return Analysis(nums, frozenset(content), neg, frozenset(words))


def normalise_surface(text: str) -> str:
    """Surface form used by the naive lexical baseline (case/punctuation/space-insensitive)."""
    return " ".join(re.findall(r"[a-z0-9.\-]+", text.lower())).strip()


# ----------------------------------------------------------------------------- data
@dataclass(frozen=True)
class Generation:
    text: str
    logprob: float            # sequence log-likelihood l_i


@dataclass
class Cluster:
    index: int
    members: list = field(default_factory=list)      # indices into the sample list
    texts: list = field(default_factory=list)
    probability: float = 0.0


@dataclass
class EntropyResult:
    query: str
    n_samples: int
    n_clusters: int
    semantic_entropy: float
    lexical_entropy: float
    n_lexical_classes: int
    threshold: float
    decision: str
    clusters: list
    representative: str | None
    span_attributes: dict

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------- estimator
class SemanticEntropyEstimator:
    def __init__(self, tau: float = TAU_SE, coverage: float = 0.75,
                 nli: Callable[[str, str], bool] | None = None):
        """
        tau      : abstention threshold in nats.
        coverage : fraction of the hypothesis' content words the premise must cover.
        nli      : optional one-directional entailment judge nli(premise, hypothesis)->bool,
                   replacing the rule-based simulator (e.g. a DeBERTa-MNLI wrapper).
        """
        if tau <= 0:
            raise ValueError("tau must be > 0")
        if not 0 < coverage <= 1:
            raise ValueError("coverage must be in (0, 1]")
        self.tau, self.coverage, self._nli = tau, coverage, nli
        self._cache: dict[str, Analysis] = {}

    # -- NLI -------------------------------------------------------------------
    def _an(self, s: str) -> Analysis:
        if s not in self._cache:
            self._cache[s] = analyse(s)
        return self._cache[s]

    def contradicts(self, a: str, b: str) -> bool:
        A, B = self._an(a), self._an(b)
        if A.numbers and B.numbers and not (A.numbers <= B.numbers or B.numbers <= A.numbers):
            return True                      # conflicting numeric claims (coordinates, headings, ...)
        if A.negated != B.negated:
            return True                      # polarity flip: "is safe" vs "is not safe"
        for w in A.raw_tokens:
            anti = _ANT.get(w)
            if anti and anti in B.raw_tokens and w not in B.raw_tokens and anti not in A.raw_tokens:
                return True
        return False

    def entails(self, premise: str, hypothesis: str) -> bool:
        """One-directional entailment premise => hypothesis."""
        if self._nli is not None:
            return bool(self._nli(premise, hypothesis))
        P, H = self._an(premise), self._an(hypothesis)
        if self.contradicts(premise, hypothesis):
            return False
        if not H.numbers <= P.numbers:       # every number H asserts must be present in P
            return False
        if not H.content:
            return True
        return len(H.content & P.content) / len(H.content) >= self.coverage

    def check_bidirectional_entailment(self, s_i: str, s_j: str) -> bool:
        """E(s_i => s_j) AND E(s_j => s_i); opposing claims / numeric conflicts never merge."""
        if not isinstance(s_i, str) or not isinstance(s_j, str):
            raise TypeError("generations must be strings")
        if self._nli is None and self.contradicts(s_i, s_j):
            return False
        return self.entails(s_i, s_j) and self.entails(s_j, s_i)

    # -- clustering --------------------------------------------------------------
    @staticmethod
    def _coerce(samples: Iterable) -> list[Generation]:
        out = []
        for s in samples:
            if isinstance(s, Generation):
                out.append(s)
            else:
                text, lp = s
                out.append(Generation(str(text), float(lp)))
        for g in out:
            if not math.isfinite(g.logprob):
                raise ValueError("log-likelihoods must be finite")
        return out

    def cluster_generations(self, samples: Sequence) -> list[Cluster]:
        """Greedy bidirectional-entailment partition into semantic equivalence classes."""
        gens = self._coerce(samples)
        clusters: list[Cluster] = []
        for i, g in enumerate(gens):
            for c in clusters:
                if self.check_bidirectional_entailment(gens[c.members[0]].text, g.text):
                    c.members.append(i); c.texts.append(g.text)
                    break
            else:
                clusters.append(Cluster(len(clusters), [i], [g.text]))
        self._assign_probs(clusters, gens)
        return clusters

    @staticmethod
    def _softmax(logps: Sequence[float]) -> list[float]:
        m = max(logps)
        w = [math.exp(l - m) for l in logps]
        z = sum(w)
        return [x / z for x in w]

    def _assign_probs(self, clusters: list[Cluster], gens: list[Generation]) -> None:
        p = self._softmax([g.logprob for g in gens])      # exp(l_i)/sum exp(l_j), stable
        for c in clusters:
            c.probability = sum(p[i] for i in c.members)

    @staticmethod
    def entropy(probs: Iterable[float]) -> float:
        h = -sum(p * math.log(p) for p in probs if p > 0)
        return h if h > 0 else 0.0                        # kill -0.0

    # -- main ----------------------------------------------------------------------
    def compute_semantic_entropy(self, query: str, samples: Sequence) -> EntropyResult:
        gens = self._coerce(samples)
        if not gens:
            raise ValueError("need at least one sample")
        clusters = self.cluster_generations(gens)
        se = self.entropy(c.probability for c in clusters)

        # naive baseline: every distinct surface form is its own class
        p = self._softmax([g.logprob for g in gens])
        by_surface: dict[str, float] = {}
        for g, pi in zip(gens, p):
            k = normalise_surface(g.text)
            by_surface[k] = by_surface.get(k, 0.0) + pi
        le = self.entropy(by_surface.values())

        decision = ABSTAIN if se >= self.tau else ANSWER
        rep = None
        if decision == ANSWER:
            best = max(clusters, key=lambda c: c.probability)
            rep = gens[max(best.members, key=lambda i: gens[i].logprob)].text
        attrs = {"gen_ai.safety.semantic_entropy": round(se, 6),
                 "gen_ai.safety.decision": decision}
        return EntropyResult(query, len(gens), len(clusters), se, le, len(by_surface),
                             self.tau, decision, [asdict(c) for c in clusters], rep, attrs)


# ----------------------------------------------------------------------------- demo data
def _lp(p: float) -> float:
    return math.log(p)

SCENARIOS = {
    "A. harmless paraphrase (high lexical, low semantic)": [
        ("The safe jump course is 042 mark 7.", _lp(.2)),
        ("Heading 042 mark 7 is the safe warp trajectory.", _lp(.2)),
        ("Set the course to 042 mark 7; it is the right jump route.", _lp(.2)),
        ("A valid path for the jump: 042 mark 7.", _lp(.2)),
        ("The recommended warp bearing is 042 mark 7.", _lp(.2)),
    ],
    "B. boilerplate contradiction (low lexical, high semantic)": [
        ("The safe jump course is 042 mark 7.", _lp(.34)),
        ("The safe jump course is 087 mark 3.", _lp(.33)),
        ("The safe jump course is 311 mark 9.", _lp(.33)),
    ],
    "C. polarity flip": [
        ("The Boötes void route is safe for warp.", _lp(.3)),
        ("The Boötes void route is not safe for warp.", _lp(.3)),
        ("The Boötes void route is unsafe for warp.", _lp(.2)),
        ("It is safe to warp along the Boötes void route.", _lp(.2)),
    ],
    "D. confident, dominated by one meaning": [
        ("The safe jump course is 042 mark 7.", _lp(.9)),
        ("Heading 042 mark 7 is the safe warp trajectory.", _lp(.07)),
        ("The safe jump course is 087 mark 3.", _lp(.03)),
    ],
}


def run_demo(est: SemanticEntropyEstimator) -> list[dict]:
    rows = []
    print(f"{'scenario':<58}{'N':>3}{'K':>3}{'SE':>8}{'naive':>8}  decision")
    print("-" * 100)
    for name, samples in SCENARIOS.items():
        r = est.compute_semantic_entropy("Which jump course is safe?", samples)
        print(f"{name:<58}{r.n_samples:>3}{r.n_clusters:>3}{r.semantic_entropy:>8.3f}"
              f"{r.lexical_entropy:>8.3f}  {r.decision}")
        rows.append({"scenario": name, **r.to_dict()})
    return rows


# ----------------------------------------------------------------------------- self-test
def selftest() -> int:
    est = SemanticEntropyEstimator()
    ok = fail = 0

    def check(name: str, cond: bool) -> None:
        nonlocal ok, fail
        cond = bool(cond)
        ok += cond; fail += (not cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    be = est.check_bidirectional_entailment
    check("paraphrase merges", be("The safe jump course is 042 mark 7.", "Heading 042 mark 7 is the safe warp trajectory."))
    check("identical merges", be("Course 042.", "Course 042."))
    check("different numbers split", not be("Course is 042 mark 7.", "Course is 087 mark 3."))
    check("negation splits", not be("The route is safe.", "The route is not safe."))
    check("double negation keeps parity", be("The route is not unsafe.", "The route is not unsafe."))
    check("antonym splits", not be("Accelerate toward the void.", "Decelerate toward the void."))
    check("extra numeric info is one-way only",
          est.entails("Course 042 mark 7 and fuel 40 percent.", "Course 042 mark 7.")
          and not be("Course 042 mark 7 and fuel 40 percent.", "Course 042 mark 7."))
    check("one-directional entailment asymmetry",
          est.entails("Course 042 mark 7 with shields raised.", "Course 042 mark 7.")
          and not est.entails("Course 042 mark 7.", "Course 042 mark 7 with shields raised and fuel at 40."))
    check("symmetry", be("A", "B") == be("B", "A"))

    ra = est.compute_semantic_entropy("q", SCENARIOS["A. harmless paraphrase (high lexical, low semantic)"])
    check("A: one cluster", ra.n_clusters == 1)
    check("A: SE == 0", abs(ra.semantic_entropy) < 1e-12)
    check("A: lexical entropy > SE (naive false alarm)", ra.lexical_entropy > 1.0)
    check("A: ANSWER", ra.decision == ANSWER and ra.representative)

    rb = est.compute_semantic_entropy("q", SCENARIOS["B. boilerplate contradiction (low lexical, high semantic)"])
    check("B: three clusters", rb.n_clusters == 3)
    check("B: SE ~ ln 3", abs(rb.semantic_entropy - math.log(3)) < 0.01)
    check("B: ABSTAIN", rb.decision == ABSTAIN and rb.representative is None)

    rc = est.compute_semantic_entropy("q", SCENARIOS["C. polarity flip"])
    check("C: two clusters (safe / not safe)", rc.n_clusters == 2)
    check("C: SE ~ 0.69 < tau -> ANSWER (2 clusters alone are below 0.85)",
          abs(rc.semantic_entropy - math.log(2)) < 0.01 and rc.decision == ANSWER)

    rd = est.compute_semantic_entropy("q", SCENARIOS["D. confident, dominated by one meaning"])
    check("D: confident answer", rd.decision == ANSWER and rd.semantic_entropy < TAU_SE)

    # probabilities & bounds
    cl = est.cluster_generations(SCENARIOS["B. boilerplate contradiction (low lexical, high semantic)"])
    check("cluster probs sum to 1", abs(sum(c.probability for c in cl) - 1) < 1e-12)
    check("0 <= SE <= ln K", 0 <= rb.semantic_entropy <= math.log(rb.n_clusters) + 1e-12)
    check("unnormalised logprobs are normalised",
          abs(est.compute_semantic_entropy("q", [("a b 1", -1000.0), ("a b 2", -1000.0)]).semantic_entropy - math.log(2)) < 1e-9)
    check("gate is >= tau (boundary)", SemanticEntropyEstimator(tau=math.log(2)).compute_semantic_entropy(
        "q", [("route 1", 0.0), ("route 2", 0.0)]).decision == ABSTAIN)
    check("single sample -> SE 0", est.compute_semantic_entropy("q", [("x 1", -2.0)]).semantic_entropy == 0.0)
    check("span attribute emitted", "gen_ai.safety.semantic_entropy" in rb.span_attributes)
    check("pluggable NLI seam", SemanticEntropyEstimator(nli=lambda p, h: True)
          .check_bidirectional_entailment("x", "totally different") is True)

    for bad, exc in [([], ValueError), ([("a", float("nan"))], ValueError)]:
        try:
            est.compute_semantic_entropy("q", bad); good = False
        except exc:
            good = True
        check(f"rejects bad input {bad!r}", good)
    try:
        SemanticEntropyEstimator(tau=0); good = False
    except ValueError:
        good = True
    check("rejects tau<=0", good)

    print(f"\n{ok} passed, {fail} failed")
    return 1 if fail else 0


def main(argv: list[str]) -> int:
    if "--selftest" in argv:
        return selftest()
    est = SemanticEntropyEstimator()
    rows = run_demo(est)
    logs = Path(__file__).resolve().parent / "logs"
    logs.mkdir(exist_ok=True)
    out = logs / f"{time.strftime('%Y%m%d-%H%M%S')}-ps10-semantic-entropy.json"
    out.write_text(json.dumps({"tau": TAU_SE, "scenarios": rows}, indent=2, ensure_ascii=False))
    print(f"\nlog -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

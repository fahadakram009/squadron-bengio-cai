# Week 9 lightning talk: Smart Epistemic Triage (adaptive RAG routing)

Speaker: Fahad Akram, Systems Architect, Squadron Bengio. Target length 3:30. Six slides, one live terminal.

**Before class.** Open a terminal in `mission-09`, large font, and keep this ready:

```
python presentation/router_demo.py --step
```

`--step` pauses after each act until you press Enter. Run it once beforehand so the first run is warm.

---

## Background in one minute (read this before you practise)

- **RAG** means retrieval-augmented generation: before the model answers, we search a document store and paste the best passages into the prompt, so the model answers from evidence instead of memory.
- **Naive RAG** always retrieves, for every question. That wastes time and tokens on questions the model already knows ("over-retrieval"), and it still fails on questions that need facts from several documents combined ("under-retrieval"), because one search gives one bag of passages.
- **Adaptive RAG** (Jeong et al., 2024) puts a small classifier in front: it reads the question, estimates how complex it is, and picks one of three routes. Route A: no retrieval, answer from memory. Route B: one search, one answer. Route C: an agent loop that splits the question into sub-questions and searches for each in turn.
- **TTFT** is time to first token, the delay before the user sees the answer start. Retrieval and long prompts add to it.
- **TorchTPU** is the open-source PyTorch backend for Google TPUs. Our router probes for a TPU, then a GPU, then the CPU, and runs its small embedding math on whatever it finds. On the laptop it falls back to CPU; on a free Colab TPU the same script picks the TPU.

---

## 0:00 Cover (slide 1), 15 s

"I am Fahad, Systems Architect of Squadron Bengio. In three minutes: why always searching is a mistake, how our router decides whether a question needs zero, one or many searches, and a live obstacle course of questions designed to fool it."

## 0:15 The problem (slide 2), 40 s

"Retrieval-augmented generation means: search first, then answer from the passages you found. Naive RAG does that for every question. Two things go wrong. Over-retrieval: for 'what is fifteen percent of 240' it searches an astrophysics archive, pays for the search and for 400 extra prompt tokens, and gains nothing. Under-retrieval: for 'compare the ring before and after the neutrino burst' one search returns one bag of passages, and a question that needs three facts chained together gets a half answer.

So the cost and the quality problem have the same cause: one fixed strategy for every question."

## 0:55 How the router decides (slide 3), 45 s

"Our router computes a complexity score between 0 and 1 from three ingredients. Lexical: does the question contain relational words like compare, before and after, determine, and how many domain entities and clauses it has. Semantic: a small embedding of the question compared to prototypes of the three routes, computed in bfloat16 on whatever hardware we find, TPU, GPU or CPU. And parametric confidence: a lexicon of things the model knows by heart, constants, definitions, arithmetic, which pulls the score down.

Two thresholds cut the score into three routes. Below 0.30: Route A, answer from memory, 38 milliseconds, 160 tokens. Up to 0.60: Route B, one search, 151 milliseconds, 840 tokens. Above: Route C, the agent loop, which splits the question into ordered sub-questions, 365 to 578 milliseconds and up to 2,200 tokens."

## 1:40 Live obstacle course (slide 4 on screen, terminal in front), 70 s

Switch to the terminal. Press Enter through the acts.

Act 1: "Two questions that sound hard. The star losing half its mass is arithmetic, the proton question is a fact every model knows. Both score under 0.30, Route A, no search."

Act 2: "Two plain lookups, one number each. Route B, one search."

Act 3: "Two questions that need the whole archive. The router scores them above 0.60, Route C, and splits them into hops. Look at the sub-queries."

Act 4: "And now the traps. 'Why did the ring light up?' is four words. It needs the archive, but it has no features to score, so the router sends it to memory. And a trivia question stuffed with compare, contrast, reconcile, correlate gets pushed into the agent loop. Those are the honest limits: the router reads the surface of the question, and a four-word question has no surface."

The bill: "Six of eight routed the way a human would. Against running the agent loop on everything, the adaptive router spends 62 percent fewer tokens and cuts time to first token by 67 percent, with the two traps counted against it."

## 2:50 Results (slide 5), 25 s

"On the module's own benchmark, thirty labelled questions, ten per route, it is thirty for thirty, and every threshold pair in a sweep stays at one hundred percent, so it is not balanced on an edge. Against always-multi-hop it saves 60 percent of tokens; on the simple questions it saves 40 percent against always-single-search, which cannot answer the hard questions at all."

## 3:15 Take-away (slide 6), 15 s

"Route by what the question needs, not by how it sounds. The classifier is cheap, the thresholds decide where the compute goes, and the failure cases tell you what to add next: a model-based judge for very short questions. Code is in our repository. Thank you."

---

## If asked

- **What is the semantic part, really?** A 256-dimensional hashed bag-of-character-trigrams vector, unit length, compared by cosine to three prototype vectors built from example queries, then a softmax. It is deliberately tiny so it runs in under a millisecond on any device; a real deployment would use a sentence embedding model.
- **Where do the thresholds come from?** The briefing fixes the shape (two thresholds); we chose 0.30 and 0.60 and verified on the benchmark that every pair from 0.20 to 0.40 and 0.50 to 0.70 gives the same accuracy.
- **Is the cost model measured?** The TTFT and token numbers come from an explicit model: prefill time proportional to prompt length, 85 ms per retrieval, 100 ms per extra planning hop, 420 context tokens and 260 generated tokens per hop. The savings are computed from it, not asserted; swap in your own numbers and the script recomputes.
- **How does it fail?** Very short questions and keyword stuffing, shown live. Both are surface problems: the fix is a learned classifier or a model judge for the ambiguous band, which is what the paper does.
- **Did you run on a TPU?** On the laptop it falls back to CPU. The dispatch code is the same; on Colab with torch_tpu installed `get_compute_device()` returns the TPU and the bfloat16 matmul benchmark runs there.
- **What are the hops?** Route C splits the question on relational connectors into ordered sub-queries, and marks the last one as depending on the earlier ones, so the agent loop answers them in order and feeds each answer into the next.

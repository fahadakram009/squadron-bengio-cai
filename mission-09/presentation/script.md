# Week 9 lightning talk: smart search routing for AI assistants

Speaker: Fahad, Systems Architect, Squadron Bengio. Target length 3:30. Eight slides, one live terminal.
The same notes are in the notes pane of `Week09_Adaptive_RAG_Routing.pptx`.

**Before class.** Open a terminal in `mission-09`, large font, and keep this ready:

```
python presentation/router_demo.py --step
```

`--step` pauses after each act until you press Enter. Run it once beforehand so the first run is warm.

---

## Background in plain words (read this once before you practise)

- **Looking things up.** Modern AI assistants do not only answer from memory. For many questions they first search a collection of documents, read the pages that look related, and answer from those pages. The technical name is retrieval-augmented generation, RAG. You can just say "looking things up".
- **Why it helps.** Facts the AI never learned, or learned wrong, come from real documents, so it makes up fewer things.
- **Why it costs.** Every lookup takes time, and the pages it finds make the prompt about 420 words longer. The AI has to read all of that before it can start answering. "Tokens" are roughly words.
- **The mistake.** A simple system looks up for every question, even "what is 15 percent of 240". And for questions that need several facts in a row, one lookup is not enough.
- **Our fix.** A tiny judge reads the question first and picks a route: A, answer from memory; B, one lookup; C, split the question into smaller ones and look each up in turn.
- **Hardware.** The judge's small piece of maths runs on whatever the computer has: Google's free TPU chips, a graphics card, or a plain laptop. Same code everywhere.

---

## 0:00 Cover (slide 1), 15 s

"Hello everyone, I am Fahad from Squadron Bengio. My topic is smart search routing for AI assistants. In three minutes: how an AI assistant looks things up and why doing that for every question is a mistake; how our small judge decides whether a question needs no lookup, one lookup, or several; and a live test with questions built to trick it."

## 0:15 How an AI looks things up (slide 2), 35 s

"Modern AI assistants do not only answer from memory. For many questions they first search a collection of documents, take the pages that look related, read them, and answer from those pages. That is good: facts the AI never learned come from real documents, so it makes up fewer things. The catch is cost. Every lookup takes time, and the pages make the prompt about four hundred words longer. A simple system does this for every question, even when the question does not need it."

## 0:50 The problem (slide 3), 35 s

"Two things go wrong. Too much looking up: for 'what is fifteen percent of 240' the system searches a space-science archive for a multiplication, 151 milliseconds and 840 words, when memory would cost 38 milliseconds and 160 words. Too little looking up: for a question that compares the ring before and after the explosion, one search brings back one pile of pages, but the question needs three facts in a row, so the answer is only half right. Same cause both times: nobody looks at the question before deciding how to answer."

## 1:25 How the judge decides (slide 4), 45 s

"Our judge gives every question a score from zero to one, from three parts. What the words say: does it ask to compare or combine things, how many technical names, how many parts. What it looks like: how similar it is to known examples of each route, a tiny piece of maths that runs on any computer. And what the AI already knows: constants, definitions, arithmetic pull the score down.

Two cut-off points turn the score into a route. Below 0.30: answer from memory, 38 milliseconds. Up to 0.60: one lookup, 151 milliseconds. Above 0.60: split the question into smaller ones, look each up, join the answers. That is the expensive route, up to 578 milliseconds."

## 2:10 Live obstacle course (slide 5 on screen, terminal in front), 55 s

Switch to the terminal and press Enter between the acts.

Act 1: "Two questions that sound hard but are not. The star losing half its mass is arithmetic. The proton question is a fact every AI knows. Low score, no lookup."

Act 2: "Two plain lookups, one number each. Route B."

Act 3: "Two questions that need several facts. High score, Route C, and you can see the smaller questions the judge made."

Act 4: "The traps. 'Why did the ring light up?' is four words. It needs a lookup, but it is too short to judge, so it goes to memory. And a simple question dressed up in fancy words gets pushed into the expensive route. Those are the honest limits: the judge reads the surface of the question."

## 3:05 The savings (slide 6), 20 s

"Compared with doing several lookups for everything, the only fixed strategy that answers every question, the judge cuts the words the AI reads by sixty-two percent and starts answering sixty-seven percent sooner, with the two traps counted against it. On our test set of thirty questions it gets thirty right."

## 3:25 The lesson and thanks (slides 7 and 8), 15 s

"Decide by what the question needs, not by how it sounds. The judge is cheap, two numbers set the budget, and the same code runs on any computer. Code is in our repository. Thank you, questions?"

---

## If asked

- **How does the judge measure what a question looks like?** It turns the question into a short list of numbers and compares it with example questions for each route. It is kept tiny so it runs anywhere; a real product would use a bigger language model for this step.
- **Where do 0.30 and 0.60 come from?** We chose them and checked that moving them up or down by a lot does not change the test results.
- **Are the times and word counts measured?** They come from a simple cost model: a search takes 85 milliseconds, each extra round adds 100, each lookup adds 420 words of reading. Change the numbers and the script recalculates.
- **How does it fail?** Very short questions, and simple questions dressed up in fancy words, as shown live. The fix is a smarter judge for the unclear middle cases.
- **Did it run on special hardware?** On my laptop it runs on the normal processor. The same code picks Google's free TPU chip automatically when one is there.
- **What are the smaller questions in Route C?** The judge splits the question at words like "compare" or "and then", keeps them in order, and marks the last one as depending on the earlier ones, so the lookups happen in the right order.

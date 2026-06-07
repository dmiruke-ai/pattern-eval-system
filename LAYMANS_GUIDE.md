# A Layman's Guide to the Six Experiments

*Written for curious non-technical readers — lawyers, doctors, historians, anyone who wants to understand what this research actually means.*

---

## Why This Research Matters

Artificial intelligence systems are being trusted with increasingly important decisions: summarizing medical records, advising on legal documents, writing software that runs hospitals and banks. But there is a troubling gap. We can watch what an AI *outputs*, but we cannot easily see *why* it produced that output. Did it reason carefully from the evidence, or did it pattern-match on something superficial and get lucky? Does its explanation reflect its actual reasoning, or is it a polished story constructed after the fact?

This gap is an AI safety problem. If we cannot understand how an AI reaches its conclusions, we cannot know when to trust it, when to correct it, or how to make it more reliable. The six experiments in this project probe that gap directly. They use a controlled testbed — a small, well-understood system — to ask pointed questions about how a language model (the kind of AI behind ChatGPT) actually processes information. The findings are sometimes reassuring and sometimes unsettling, but all of them sharpen our understanding of what goes on inside these systems.

---

## The Setup: A Pattern-Matching Library

To run experiments on an AI, you need a situation where you know the right answer in advance. This project uses a "pattern library" as its testbed — think of it as a cookbook of software recipes.

Each recipe (called a "pattern") is a standard, named solution to a common engineering problem. For example: the "Circuit Breaker" pattern describes how to stop a failing service from taking down the rest of a system — like a fuse in an electrical panel. The "Producer-Consumer" pattern describes how to have one part of a system generate work and another part process it, like an assembly line.

The AI's job is to read a question, look up the right recipe, and explain its choice. Because the recipes are well-defined and the right answers are known, we can measure precisely when and why the AI gets things right or wrong — and, crucially, we can peer inside the AI while it works to see what it's actually doing.

---

## Experiment 1: Where Does the AI "Look"?

**The question:** When the AI is figuring out which recipe fits a problem, which exact word in the recipe name triggers its decision?

Imagine you are a detective, and you want to know not just that someone solved a case, but *at what moment* they knew the answer. Was it when they saw the footprint? The letter? Or only at the end, after gathering all the evidence?

To find out, researchers used a technique called "activation patching" — a way of swapping out one piece of information inside the AI's brain mid-thought and watching whether its answer changes. Think of it as replacing a single ingredient in a recipe mid-cooking and seeing whether the dish comes out differently. If swapping *that* ingredient changes the dish, you know it mattered.

**What they found:** The AI commits to its answer at the very *first word* of the recipe name. In "Circuit Breaker", it's "Circuit." In "Producer-Consumer", it's "Producer." Not after reading the whole name. Not after reasoning through the description. The first word — and the decision is essentially made.

This is surprising and a little alarming. It means the AI is not carefully weighing all the evidence before concluding. It latches onto the first signal and runs with it. A good lawyer builds a case from all available evidence; this AI is more like someone who hears the first word of a case name and thinks they already know the verdict.

---

## Experiment 2: Can We Tell If the AI Is Paying Attention?

**The question:** Can we build a detector that tells us whether the AI is genuinely reading real, meaningful text — versus processing gibberish?

Imagine a student taking an exam. You'd like to know: is this student actually engaging with the question, or are they just filling in words at random? Could you tell by monitoring their brain activity?

The researchers trained a simple detector — a "grounding probe" — by feeding the AI real recipe names in some cases, and scrambled nonsense (like "xqPbr-Zzzkk") in others. The detector learned to distinguish the two by examining patterns in the AI's internal states, the way a doctor might read an EEG to tell whether a patient is awake or asleep.

**What they found:** The detector works perfectly at distinguishing "real text" from "gibberish." It achieves 100% accuracy on that task.

But here is the catch: it cannot tell whether the real text the AI is reading is the *correct* answer to the question. It can tell you the student is genuinely reading a question — but not whether they've understood it correctly. The knowledge of "which answer is right" is buried somewhere deeper, in a part of the AI's processing that a simple detector cannot reach.

This is a meaningful result even though it sounds like a limitation. It tells us that "is the AI engaged?" and "is the AI right?" are genuinely different questions, encoded differently inside the model.

---

## Experiment 3: Is the AI's Explanation Its Real Reason?

**The question:** When an AI writes out a step-by-step explanation of its reasoning, does that explanation actually *cause* its answer — or is it written afterward, like a rationalization?

Think of a student who is very good at mental arithmetic. They see "12 times 13" and instantly know the answer is 156. They then write out a "worked solution" showing each step — but the steps didn't produce the answer; the answer was already there, and the steps were constructed to look convincing.

This is called "post-hoc rationalization," and it is a well-known human tendency. The question is whether AI systems do the same thing.

The researchers tested this by asking the AI to explain its reasoning (a technique called "chain-of-thought" — making the AI "show its work"). They then checked whether the explanation actually *predicted* and *caused* the final answer, or whether the answer was already determined before the explanation was written.

**What they found:** The AI writes its explanations *after* the answer is effectively decided. The explanation does not cause the answer. It is a plausible-sounding story, constructed to accompany a conclusion that was already reached by a different, faster, less transparent process.

This has serious implications. If you are relying on an AI's explanation to understand its reasoning — to audit a decision, to hold it accountable — you may be reading a performance, not a transcript of actual thought.

---

## Experiment 4: What Happens When a Word Is Ambiguous?

**The question:** What happens when the AI's reading system can't cleanly see a whole word?

AI language models do not read words the way humans do. They read in chunks called "tokens" — fragments that may or may not align with word boundaries. The word "Producer" gets split into "Pro" and "ducer." This is a technical detail that turns out to have significant practical consequences.

Here is the analogy: imagine you are reading a document through a frosted-glass window, and all you can see is the first three letters of each word. "Pro" could be the start of "Protocol," "Proxy," "Professor," or "Producer." If the document uses any of these words near each other, you might confuse them.

**What they found:** When the AI encounters the "Producer-Consumer" pattern, the "Pro" fragment it reads is shared with dozens of other concepts. This creates genuine confusion — the AI's confidence in its answer drops, it retrieves less accurate results, and its performance becomes inconsistent. It is not that the AI is unintelligent; it is that its reading system introduces an artificial ambiguity that a human reader would never experience.

This experiment reveals a concrete, fixable flaw: the way the AI tokenizes (chops up) words can create false similarities between unrelated concepts, leading to mistakes that have nothing to do with reasoning ability.

---

## Experiment 5: Can We Tell If the AI Is Using the RIGHT Answer?

**The question:** Can we build a detector that tells us not just whether the AI is reading real text (Experiment 2), but whether it's reading the *correct* real text?

This is the natural follow-up to Experiment 2. You can tell the student is genuinely reading a question. Can you also tell whether they've identified the right answer?

**What they found:** No — at least not with a simple detector.

The probe from Experiment 2 tells you reliably that the AI is engaged with real content. But when you try to train a detector that distinguishes "reading the correct recipe" from "reading a plausible but wrong recipe," the detector fails. It cannot reliably tell the difference.

This is the most sobering result in the series. The information that distinguishes "right answer" from "plausible wrong answer" is not sitting in a place that a simple monitoring tool can find. It is not that the information is absent — the AI does behave differently when it has the right answer versus the wrong one, but only in its final output. Internally, the difference is too subtle for a simple grounding detector to catch.

The implication: building an "AI integrity checker" that reliably flags wrong-but-confident answers is harder than it looks. The easy version of this tool (Experiment 2) works, but only catches the most obvious failure mode.

---

## Experiment 6: Instructions vs. Context — Which Wins?

**The question:** When you explicitly tell an AI "you MUST use X," but the material you've given it points toward Y, which does it follow?

Every time someone uses an AI assistant, there are two sources of guidance competing for the AI's attention: the *instructions* (what you tell it to do) and the *context* (the documents, examples, or data you've given it). Usually these agree. But what happens when they conflict?

Imagine you're a new employee. Your manager hands you a written policy saying "always follow procedure X." But the file you're working on was clearly set up to use procedure Y, and that's what all your colleagues seem to do. Which do you follow?

**What they found:** The AI follows the context 67% of the time, even when the instructions explicitly say otherwise — and even when the word "MUST" is added for emphasis. Saying it louder does not help. The AI has learned, from its training on enormous amounts of human-written text, that context usually overrides stated rules — because in most real-world text, it does.

There is a further wrinkle: when the context itself is ambiguous (as in Experiment 4, where a word is only half-visible), neither the instructions nor the context wins cleanly. The AI becomes genuinely uncertain, and its behavior becomes inconsistent.

This matters enormously for anyone deploying AI in a professional setting. You cannot reliably override an AI's behavior through instructions alone if the context it has been given points in a different direction.

---

## What All 6 Experiments Say Together

Taken together, the six experiments paint a coherent picture of how this AI actually works — and it is different from how it appears to work.

The AI makes decisions early, at the first signal, not after deliberate analysis. Its explanations are constructed after the fact, not before. It can be reliably detected when it's engaged with real content, but not when it's wrong. Its reading system introduces ambiguities that have nothing to do with intelligence. And its behavior is shaped more by the material you give it than the instructions you write.

This is not a portrait of a careful, deliberate reasoner. It is a portrait of a very fast pattern-matcher that has learned to produce convincing-sounding explanations for whatever it quickly concludes. That does not make it useless — it can be extraordinarily powerful — but it means that trusting it requires understanding its failure modes, not just its successes.

---

## What Comes Next

The research points toward three concrete next steps.

**First:** Fix the tokenization problem. Since word-fragmentation causes measurable confusion (Experiment 4), it is worth exploring whether using whole-word identifiers — or adding a preprocessing step that presents recipe names as single units — improves reliability. This is a narrow, tractable engineering problem.

**Second:** Build better grounding tools. The Experiment 2 probe works for the easy case (real vs. gibberish). The challenge is extending it toward the harder case: distinguishing "confident and correct" from "confident and wrong." This likely requires more sophisticated detectors that look at multiple layers of the AI's processing simultaneously, not just one signal.

**Third:** Study instruction-context conflicts more systematically. The 67% figure from Experiment 6 is striking, but it comes from one testbed. A rigorous follow-up would test this across many domains and instruction styles to understand when instructions can override context, and when they cannot. That knowledge would directly inform how AI systems should be deployed in high-stakes settings where instructions and context may conflict.

---

*This guide summarizes experiments documented in the Q1 through Q6 research papers in this repository. Technical details, figures, and statistical analysis are available in those documents.*

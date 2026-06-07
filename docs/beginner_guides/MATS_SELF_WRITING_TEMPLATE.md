# MATS Self-Writing Template Pack

This document is intentionally designed for self-writing.

Use it to draft your own MATS-facing materials in your own voice.
Do not treat anything here as submission prose. It is a scaffold.

## 1. Bare Outline

# Title

## 1. Core Research Question
## 2. Why This Question Matters To Me
## 3. Background That Brought Me Here
## 4. Why Mechanistic Interpretability Feels Like The Right Lens
## 5. What Kind Of Problems I Want To Work On
## 6. Why This Repository Exists
## 7. The Concrete Task Setup In This Project
## 8. Q1: Where Retrieved Context First Enters The Model
## 9. Q2: Whether Groundedness Is Readable From A Single Layer
## 10. Q3: Whether Chain-Of-Thought Actually Drives The Answer
## 11. Q4: Why One Pair Breaks The Main Rule
## 12. Q5: Coherence Versus Relevance
## 13. Q6: Instruction Versus Context Conflict
## 14. What The Q1-Q6 Arc Suggests Overall
## 15. Main Methodological Lessons I Learned
## 16. How My Background Shapes My Research Taste
## 17. Why Reliability / Observability / Assurance Matter To Me
## 18. What I Think Is Still Missing In Interpretability Tooling
## 19. What Research Direction I Want To Pursue Next
## 20. Why MATS Is The Right Place For That Work
## 21. What I Hope To Contribute In A MATS Stream
## 22. What I Need To Learn Or Improve
## 23. Long-Term Research Direction
## 24. Closing

## 2. Prompted Outline

### 1. Core Research Question
- What is the single deepest question you care about?
- Can you state it in one sentence without jargon?
- Why is it scientifically hard?

### 2. Why This Question Matters To Me
- Why do you personally care about it?
- What long-running curiosity does it connect to?
- Why is this not just temporary interest?

### 3. Background That Brought Me Here
- What parts of your technical background matter most?
- Which experiences shaped your research taste?
- What earlier fields or ideas connect to your current interests?

### 4. Why Mechanistic Interpretability Feels Like The Right Lens
- Why not only behavioral evaluation?
- What does mechanistic work let you ask that other methods do not?
- What kind of explanation do you consider satisfying?

### 5. What Kind Of Problems I Want To Work On
- Are you more interested in features, circuits, representations, faithfulness, monitoring, or tooling?
- Do you care more about theory, experiments, or infrastructure?
- What class of questions do you want to become good at answering?

### 6. Why This Repository Exists
- What concrete problem does the repo investigate?
- Why was retrieval-augmented behavior a good place to start?
- What did you want to learn by building this system?

### 7. The Concrete Task Setup In This Project
- What is the model asked to do?
- Why are design patterns a useful testbed?
- What makes the task controlled enough for interpretability work?

### 8. Q1
- What was the main question?
- What method was used?
- What was the main result?
- What did the control experiment change?

### 9. Q2
- What was being probed?
- What confound appeared first?
- How was it fixed?
- What did steering show?

### 10. Q3
- What faithfulness question were you asking?
- What tests were run?
- What did the CoT text look like?
- What part of the result feels most important?

### 11. Q4
- What anomaly appeared?
- Why did it matter enough to investigate?
- What role did tokenization seem to play?
- What remains unresolved?

### 12. Q5
- Why is coherence not the same as relevance?
- How were the two separated experimentally?
- What was the negative result?
- Why is that negative result still useful?

### 13. Q6
- Why is this an alignment-relevant question?
- What conflict setup was used?
- What won more often?
- What does the result suggest about prompt conflict?

### 14. Overall Arc
- What common picture emerges across the experiments?
- What changed in your mental model because of this work?
- What do these questions reveal about “using context” as a concept?

### 15. Methodological Lessons
- What mistakes or confounds taught you the most?
- What controls mattered most?
- What habits will you carry into future research?

### 16. Background And Research Taste
- What perspective do you bring that many applicants may not?
- How do infrastructure, systems, or governance concerns affect your research priorities?
- What kinds of explanations or tools do you naturally look for?

### 17. Reliability / Observability / Assurance
- Why is interpretability not only intellectually interesting to you?
- What does trustworthy AI require in your view?
- Where do you think current practice is weak?

### 18. Tooling Gaps
- What tooling gaps do you see?
- What would “observability for transformers” mean concretely?
- What kinds of tools would help researchers or engineers most?

### 19. Next Research Direction
- What is the next concrete question you want to study?
- Is it about scale, better controls, new tasks, stronger models, or better tooling?
- Why is that the right next step?

### 20. Why MATS
- What does MATS provide that you specifically need?
- Is it mentorship, research taste, community, structure, or technical feedback?
- Why now?

### 21. What I Hope To Contribute
- What could you bring to a mentor or stream?
- What strengths are already real, not aspirational?
- What kinds of projects are you prepared to execute?

### 22. What I Need To Learn
- Where are you still weak?
- What technical or conceptual gaps do you want to close?
- What would successful growth during MATS look like?

### 23. Long-Term Direction
- What larger agenda do you want to grow into?
- How do interpretability, assurance, and governance connect in your long-term view?
- What kind of researcher do you want to become?

### 24. Closing
- What final thought should a reviewer remember?
- What is the cleanest summary of your motivation and direction?
- What sentence sounds like you, not like an essay template?

## 3. Fill-In-The-Blanks Worksheet

### Title
`[Working title of your research statement]`

### Core Research Question
My central research question is: `[one sentence]`

I care about this because: `[1-3 sentences]`

What makes this hard is: `[1-3 sentences]`

### Why This Question Matters To Me
I became interested in this question when: `[brief story]`

The thread connecting my past interests to this question is: `[1-3 sentences]`

This is not a short-term interest for me because: `[1-3 sentences]`

### Background That Brought Me Here
My most relevant background is in: `[fields / roles / projects]`

The parts of that background that most shaped my research taste are: `[bullet or sentence]`

A key experience that changed how I think about AI was: `[brief example]`

### Why Mechanistic Interpretability Feels Like The Right Lens
Mechanistic interpretability is the right lens for me because: `[1-3 sentences]`

Behavioral evaluation alone feels insufficient because: `[1-3 sentences]`

The kind of explanation I find most satisfying is: `[1-2 sentences]`

### What Kind Of Problems I Want To Work On
I am most interested in: `[features / circuits / faithfulness / tooling / monitoring / geometry / etc.]`

The kinds of questions I want to get better at answering are: `[1-3 sentences]`

Methodologically, I am most drawn to: `[experiments / theory / infrastructure / mixed approach]`

### Why This Repository Exists
I built or studied this repository to investigate: `[1-2 sentences]`

I chose retrieval-augmented behavior because: `[1-3 sentences]`

The concrete thing I wanted to test was: `[1 sentence]`

### Q1
Q1 asked: `[one sentence]`

The method was: `[one sentence]`

The main result was: `[one sentence]`

What changed after controls was: `[one sentence]`

Why this mattered to my thinking: `[1-3 sentences]`

### Q2
Q2 asked: `[one sentence]`

The first apparent result was misleading because: `[one sentence]`

The corrected result was: `[one sentence]`

The steering result suggested: `[one sentence]`

Why this mattered to my thinking: `[1-3 sentences]`

### Q3
Q3 asked: `[one sentence]`

The main faithfulness result was: `[one sentence]`

The most surprising part was: `[one sentence]`

My interpretation is: `[1-3 sentences]`

### Q4
Q4 investigated: `[one sentence]`

The anomaly seemed to come from: `[one sentence]`

Why tokenization mattered here: `[1-3 sentences]`

What still feels unresolved: `[1-2 sentences]`

### Q5
Q5 asked: `[one sentence]`

The key distinction was between: `[coherence]` and `[relevance]`

The main result was: `[one sentence]`

Why the negative result is still important: `[1-3 sentences]`

### Q6
Q6 asked: `[one sentence]`

The conflict setup was: `[one sentence]`

The main result was: `[one sentence]`

The broader implication is: `[1-3 sentences]`

### Overall Arc
Across the experiments, the picture that emerges is: `[3-5 sentences]`

What changed most in my mental model is: `[1-3 sentences]`

What I now think “using context” really means is: `[1-3 sentences]`

### Methodological Lessons
The biggest lesson about controls was: `[1-3 sentences]`

The biggest lesson about causality vs readability was: `[1-3 sentences]`

The biggest lesson about overclaiming was: `[1-3 sentences]`

### Background And Research Taste
My background makes me especially sensitive to: `[reliability / observability / assurance / etc.]`

That shows up in my research taste because: `[1-3 sentences]`

A perspective I think I bring that is distinctive is: `[1-3 sentences]`

### Reliability / Observability / Assurance
I care about these because: `[1-3 sentences]`

In current AI practice, I think the main weakness is: `[1-3 sentences]`

What I want to contribute to this problem is: `[1-3 sentences]`

### Tooling Gaps
A tooling gap I see is: `[1 sentence]`

What better tooling would enable is: `[1-3 sentences]`

A concrete example of the kind of tool I want to see is: `[1-3 sentences]`

### Next Research Direction
The next question I most want to study is: `[one sentence]`

I think it is the right next step because: `[1-3 sentences]`

A concrete experiment or project in that direction would be: `[1-3 sentences]`

### Why MATS
MATS is a fit for me because: `[1-3 sentences]`

What I most want from MATS is: `[mentorship / structure / stream fit / etc.]`

Why now is the right time is: `[1-3 sentences]`

### What I Hope To Contribute
I think I could contribute: `[1-3 sentences]`

My strongest current capabilities are: `[1-3 sentences]`

The kinds of projects I am ready to execute are: `[1-3 sentences]`

### What I Need To Learn
I still need to improve in: `[areas]`

The gaps I most want to close are: `[1-3 sentences]`

A successful MATS outcome for me would be: `[1-3 sentences]`

### Long-Term Direction
Long term, I want to work on: `[1-3 sentences]`

I see interpretability connecting to assurance/governance by: `[1-3 sentences]`

The kind of researcher I want to become is: `[1-3 sentences]`

### Closing
The main thing I want a reviewer to remember is: `[1-2 sentences]`

My final summary sentence is: `[one sentence]`

## 4. Self-Writing Draft Template

# `[Your Title]`

## Core Question
`[Write 3-6 sentences in your own voice about the main question you care about.]`

## Personal Motivation
`[Write 1 short paragraph about why this matters to you personally.]`

## Relevant Background
`[Write 1 short paragraph about the parts of your background that actually matter for this research direction.]`

## Why Mechanistic Interpretability
`[Write 1 short paragraph explaining why this approach feels necessary or compelling to you.]`

## What This Project Explores
`[Write 1 short paragraph describing the repo/project in plain English.]`

## Q1
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## Q2
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## Q3
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## Q4
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## Q5
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## Q6
Question: `[your own wording]`

Method: `[your own wording]`

What I found most important: `[your own wording]`

Why it matters: `[your own wording]`

## What These Experiments Changed In My Thinking
`[Write 1 paragraph on how the whole Q1-Q6 arc changed your mental model.]`

## Methodological Lessons
`[Write 1 paragraph on what you learned about controls, confounds, and causal claims.]`

## Research Taste
`[Write 1 paragraph on the kinds of questions and standards you are drawn to.]`

## Why My Background Is Relevant
`[Write 1 paragraph connecting your background to the kind of work you want to do.]`

## What Is Missing In Current Tooling
`[Write 1 paragraph on the tooling or observability gap you think matters most.]`

## What I Want To Work On Next
`[Write 1 paragraph on your next-step agenda.]`

## Why MATS
`[Write 1 paragraph on why MATS specifically is the right environment.]`

## What I Hope To Contribute
`[Write 1 paragraph on what you can bring to a stream or mentor.]`

## What I Still Need To Learn
`[Write 1 paragraph on your growth areas.]`

## Long-Term Direction
`[Write 1 paragraph on your longer-term research direction.]`

## Closing
`[Write 3-5 sentences that sound unmistakably like you.]`


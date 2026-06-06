# MATS Fellowship — Motivation Statement

## Origins: Cambridge, 1990

During 1990, while working in the UK, I was at a bookstore in Cambridge. I picked up a couple of books on neural networks — an exploding branch of AI at the time. The framing back then was heavily physics-inspired: glass annealing processes, energy minimization, attractor states, and optimization.

I had studied engineering and later Computer Science in graduate school. During that time, symbolic AI held sway. We talked about expert systems, Parallel Distributed Processing theories, and various NLP and knowledge-structure theories by Roger Schank.

Most of my graduate work emphasized symbolic AI and computational theory, but I had read *The Society of Mind* by Marvin Minsky and did quite a bit of reading on the symbolic vs. connectionist debate. There was always a question in the back of my mind about the relationship between the symbolic and constructionist paradigms.

---

## Conceptual Spaces and the Geometry of Meaning

Then I stumbled onto Gärdenfors' *Conceptual Spaces* — the idea that meaning lives in geometric structure rather than symbol manipulation. This excited me enormously. I had always been drawn to mathematics, and the idea that human meaning could be mapped to geometric structure was genuinely intriguing. I had a longstanding interest in neurology, cognitive science, and memory, and was toying with the idea of pursuing a PhD — something I had to abandon due to other difficulties in life at the time.

Symbolic systems appeared to offer something mathematical: composition, reasoning, provability, explicit structure, and interpretability. Neural systems appeared chaotic, but they did learn, adapt, and show emergent behaviour. I wanted to find the connection between these. I was also obsessed with a question rooted in my love of science fiction and Asimov's robotic positronic brain: how will we teach AI *how to be good*?

---

## Network Science and the Long Arc

Later, while working on network routing algorithms during my time at Cisco, I was invited to write a chapter on routing algorithms for an edited book. While reviewing references, I came across Barabási's *Linked* and the field of network science. The theory showed how everything can be reduced to network phenomena, present across many domains — connected to the question of what principles govern large interconnected systems.

While not directly connected to routing, it looped back to neural networks in an interesting way. The ideas about scale-free structure, emergence, and self-organization circled back to the question I had never fully put down: whether the symbolic and constructionist paradigms were two views of the same underlying reality.

---

## Deep Learning and the "How Does It Work?" Question

In mid-2019 I started working with deep learning and vision models, then spent time with various ML and deep learning architectures. The question of *how did these work, and why* was still there.

For the last two years I have been working with GenAI, LLMs, and agentic AI at a startup. Then I encountered the work and videos on mechanistic interpretability — and had an *Aha!* moment. This is where symbols meet neurons. The geometry of representations, linear features, circuits — it mapped directly onto questions I had been sitting with since the 1990s.

---

## The Infrastructure Engineering Perspective

From a different angle: having worked extensively in infrastructure, one of the core paradigms I internalized is that infra must be secure, reliable, and always correct. If it fails, disaster follows.

When I started working with LLMs, my first instinct was to understand what was happening inside. I understood basic neural networks and transformers in principle, but had no way to track what was happening inside the network. Most AI artefacts did not fit the infra engineering paradigms of reliability, security, and observability I had worked with.

Coming from infra engineering, I kept asking: is this new AI paradigm secure, reliable, trustworthy? Can I observe what is happening in the network? Human beings can explain why and how they did something. Neural networks could not.

While LLMs were a genuinely new thing, it was also clear they would eventually be integrated into infrastructure — into mission-critical systems. Ever since I started working with generative AI, one of my biggest concerns has been: how do we know it makes sense? How do we know it can always be validated in the real world? When we integrate these technologies into mission-critical systems, how do we know they will always do the *right* thing?

---

## AEGIS and the Limits of LLM-as-Judge

I have spent time developing a framework I call **AEGIS** — an AI-artefact-independent computational framework for determining whether any action by an LLM should be allowed. It is grounded in a rigorous mathematical framework. It also led me to the realization that it is counter-intuitive to rely on another LLM to determine whether any other LLM did the right thing. The *LLM-as-judge* pattern has fundamental limits.

When I encountered mechanistic interpretability, I was extremely intrigued and wanted to experiment myself. It also crystallized a realization: reliability, trust, and safety depend on understanding the internal computation of neural networks. If we understand the internal mechanisms, we might be able to provide firmer foundations for proving the behaviour of intelligent systems.

---

## Why Mechanistic Interpretability

Mechanistic interpretability interests me because it provides a path toward an improved understanding of such models — how abstractions emerge from distributed computation, how concepts are represented in neural systems. This can lead to more capable, understandable, and reliable AI systems.

I also looked into observability tools for neural networks such as TransformerLens. What I realized is that there are no good observability tools that work at scale for large LLM models. We need counterparts to infra observability tools — the equivalents of Grafana, Jaeger (for tracing), and Datadog — but for transformers. I believe one of the main goals should be to build a scalable tool stack that allows us to directly observe the inner workings and behaviour of very large models.

---

## The Intellectual Breakthrough

When I encountered mechanistic interpretability, I experienced what felt like a genuine intellectual breakthrough. For the first time, I saw a research programme that directly addressed questions I had been carrying since the 1990s. The study of representations, features, circuits, and computational mechanisms inside neural networks appeared to offer a bridge between symbolic abstractions and neural computation. Concepts that once seemed philosophical suddenly became experimentally accessible.

Mechanistic interpretability offers a path toward understanding how abstractions emerge from distributed computation, how concepts are represented in neural systems, and how we might build AI systems that are not only capable, but also understandable, reliable, and trustworthy.

I am particularly interested in questions involving representation geometry, concept formation, symbolic structure in neural systems, and the mechanistic foundations of AI assurance. I want to contribute to a scientific understanding of intelligent systems that can support both deeper theoretical insight and practical approaches to AI safety, governance, and reliability.

---

## Looking Forward

> "Mechanistic interpretability currently feels analogous to early infrastructure observability. We can capture activations, features, and circuits, but we lack the equivalent of metrics systems, tracing systems, dependency graphs, and automated root-cause analysis. I am interested in whether ideas from observability and distributed systems can help make interpretability scalable."

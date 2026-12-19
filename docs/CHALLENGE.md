Sawt Challenge — Technical
Language: The customer conversation must be in Arabic. Goal: Show how you design, build, test, and safely improve a voice agent. We value clear thinking and honest testing. A focused working solution is better than a large unfinished system. (no ai slop please!)

The task: Build an Arabic voice agent for a restaurant. A customer should be able to call, place an order, change their mind, and complete the order naturally. The restaurant has multiple branches, delivery zones, and more than 100 menu items. You may create realistic mock data for the restaurant systems.
Provided menu fixture: 144 dishes across 12 categories, 4 branches, and category-specific options; 1,728 option rows and 20 columns.

Customer journey. The agent should:
- Greet the customer and understand whether they want delivery, pickup, information, or a complaint.
- Collect the service type and delivery location, then select a branch and calculate the delivery fee.
- Help the customer search the menu and answer questions.
- Build the order with quantities, sizes, modifiers, and notes.
- Read back the items, fees, and total.
- Get clear confirmation and create a mock order ID.
The caller will not always follow these steps in order. The agent must handle at least:
- The caller changes from delivery to pickup after sharing an address.
- The caller changes location after adding items, so the branch, availability, fee, or ETA may change.
- The caller changes or removes an item after hearing the total.
- The caller gives information early, interrupts, or corrects a misunderstanding.
- The caller asks for a complaint or human agent at any point.
Show how state, validation, and tools keep the order correct. Do not rely only on a longer prompt.

What to build:
1. A complete voice pipeline: Arabic audio -> STT -> agent and tools -> TTS -> playable Arabic audio (local flow).
2. Arabic model research: use any models/providers for the working pipeline. Separately, choose the open-source or open-weight model you believe is strongest for Arabic in each layer: STT, LLM, TTS. Research only; running them is a bonus. Document in EVALUATION.md: exact model name, version, license; why it should perform well in Arabic and this restaurant use case; evidence (Arabic benchmarks, dialect coverage, credible evaluations); how you would test it yourself (Arabic dataset, metrics, edge cases, pass criteria); one alternative considered and the tradeoff.
3. Saudi Arabic behavior. Test with: natural Saudi Arabic and common spelling differences; Arabic and Western digits; code-switching such as أبي large meal بدون صوص; corrections, interruptions, short answers; TTS pronunciation of menu items, prices, quantities, addresses, order IDs.

What to submit: GitHub repo with working code; README.md with exact setup and run commands; DESIGN.md with the architecture and journey diagram; EVALUATION.md; a 10-minute video of the agent running.
DESIGN.md questions:
Architecture: Is this one agent, multiple agents, a state machine, a graph, or a hybrid? What controls movement between steps? What data moves between steps, and what stays behind? How do you prevent stale data after the caller changes an earlier answer? How do you prevent duplicate tool calls or duplicate orders?
Context and reliability: How do you keep the 100+ item menu out of the main prompt? How do you manage conversation history and context size? What happens when a model returns invalid output or times out? Which decisions are deterministic, and which use the LLM? What would you improve before using this with real customers?

Product question: The agent is serving real customers. The restaurant asks: "If a caller orders a family meal, offer one relevant add-on before checkout. Do not repeat the offer after they decline." A direct prompt edit could change unrelated behavior (skip a step, call the wrong tool, repeat itself, sound worse in Arabic, fail on journeys that worked before). Design a product that helps a product/ops team make this change safely. Explain: the workflow from requested change to production release; how versions, test conversations, and expected results are managed; how the product shows what improved and what regressed; what you would build first and how you'd measure success. Include one simple product flow or wireframe. They are testing whether you can turn a probabilistic agent into a controlled and reversible product system.

Rubric (25% each): Journey and state design (correct movement between steps without losing or corrupting data); Working implementation (complete Arabic voice flow, reliable tools, correct order and totals); Arabic model judgment (strong open-source STT, LLM, TTS recommendations with credible Arabic evidence and an evaluation plan); Safe-change product design (versioning, evaluation, release, monitoring, rollback).
Scope: a CLI or minimal interface is enough; UI polish isn't scored. AI coding tools are allowed, but I must understand and validate the work.
Video (10 min): Part 1 end-to-end demo (one Arabic voice order, audio in to audio out, showing state, tool calls, branch selection, basket changes, total, order ID) plus how it works; Part 2 STT, LLM, TTS picks with hardware, latency and key metrics; Part 3 the product question with the workflow/wireframe.

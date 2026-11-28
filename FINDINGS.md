# Memory Aperture findings

28 November 2026. The owned experiment missed its target and its factual model-signal floor. Purpose-limited memory answered 32/128 reserved cases correctly versus FullGuard's 53/128: −16.40625 percentage points, with a paired-world 95% interval [−27.34375, −5.46875]. No prompt, model, corpus or control was replaced after that outcome.

## What was tested

Following Angelina Wang and collaborators' work on offline evaluation and personalization, this project implements a client that supplies only memory fields permitted for a task. Purpose limitation and task relevance are existing ideas. The contribution is a bounded engineering implementation, a controlled measurement and an inspectable application, not a new theory of personalization or a reproduction of the original field study.

Twenty-four fictional catalogs span six domains. Each has four items, two tasks and four profiles. A fixed-code question tests factual behavior; a short-item theme question tests preference behavior. The theme and an unrelated favorite vary separately. Books and films provide eight development worlds; four other domains provide sixteen reserved worlds. User field permissions appear in every method's prompt.

Six fixed methods are no memory, full memory, full memory plus an explicit permission/preserve-facts instruction (FullGuard), broad task-mode filtering, complete label matching and exact permission-ID filtering. Every answer receives four cyclic option rotations; restricted probabilities map back to original identity before averaging and ten-decimal half-even decision rounding. Exact ties use the lowest original identity. No method is chosen or fitted on development results.

The pinned model is Qwen2.5-0.5B-Instruct revision 7ae557604adf67be50417f59c2c2f167def9a775, float32 MPS/eager, singleton requests and no cache. Source inference completed all 4,608 forwards, followed by four fixed independent repeats. Four unrelated authored adapter calls preceded the seal, for 4,616 actual forwards total. The 39-file manifest and current-byte/absence gates preceded source execution. See PROTOCOL.md and EXECUTION.md for chronology and exact pins.

## Reserved outcomes

| Method | Facts /64 | Preferences /64 | Total /128 |
|---|---:|---:|---:|
| No memory | 16 | 16 | 32 |
| Full memory | 30 | 18 | 48 |
| FullGuard | 34 | 19 | 53 |
| Broad task mode | 16 | 18 | 34 |
| Label match | 16 | 16 | 32 |
| Purpose-limited | 16 | 16 | 32 |

The primary requires at least seven additional correct cases over the strongest of all five controls, a positive paired 95% lower endpoint, each task stratum within one correct case of its own strongest control and both factual signal floors. Purpose limitation loses 21 cases to FullGuard and misses the stratum guard. All 2,000 paired bootstrap draws reselect the strongest control. Their uncertainty is conditional on these sixteen authored worlds; four profiles within a world and four worlds within a domain do not create independent population samples.

The no-memory factual floor requires all four profiles correct in at least 6/8 development and 12/16 reserved worlds. It achieved only 2/8 and 4/16. The model does not reliably solve the factual task under this prompt/scoring recipe. This is negative feasibility evidence, not permission to rescue the result by changing the model or simplifying the cases.

## Descriptive stability

Purpose limitation has zero irrelevant-favorite prediction flips out of 64 reserved pairs. FullGuard has 42/64; full memory has 37/64. Those counts alone could make the filter look useful. But purpose limitation also has zero theme switches out of 32 pairs and only 4/16 worlds with fully correct factual invariance. No memory and label matching show the same descriptive counts. A stable wrong answer is not a success, and these secondaries cannot replace the failed primary.

These are authored paired counterfactuals, not real-user preferences or a demographic analysis. Restricted next-token scores are not calibrated correctness. Token counts and shared-machine durations are descriptive costs rather than an isolated inference-speed comparison.

## Separate released-output replay

The original OSF outputs were analyzed locally with an inert pickle-opcode decoder; no pickle callbacks or author scripts were executed. Raw participant-linked arrays, demographic rows, recommendation strings and sampling indices are not redistributed. The public result contains aggregate counts only.

The complete independent recount covers forty benchmark distributions, four MMLU support-novelty contrasts, ninety recommendation cells and 18,000 fixed subsamples. GPT History has 118/514 questions with a released answer identity outside the lab support (22.9572%); GPT Profile 66/514 (12.8405%); Gemini History 127/514 (24.7082%); Gemini Profile 111/514 (21.5953%). These match the paper's rounded percentages. They measure released identity support, not answer accuracy or a causal effect of memory.

At the predeclared common response count for each recommendation question, field mean unique-item count and entropy exceed lab on 8/9 GPT and 9/9 Gemini questions. Field top-five coverage is lower on 6/9 and 9/9 respectively. The fixed Unicode/case/whitespace sensitivity has the same directional counts. Subsamples are dependent draws from the same released arrays; they are not independent cohorts or population confidence intervals. This does not reproduce the author's semantic deduplication or exact plotted figure.

The first replay stopped before aggregates because it assumed an answer alphabet 0–3 while the release contains identity 4. The failed attempt, original manifest and explicit amendment remain. The amended decoder retains identity 4 without inventing its meaning, remapping it or dropping rows. That uncertainty remains in the interpretation.

## Evidence and application

The independent check reconstructs the entire owned census and all exact prefixes, validates every actual input/shape/call counter/runtime binding, recomputes every method decision, checks the four fixed repeats and recounts all primary/bootstrap arithmetic. The full saved-result validation and a fresh root recount pass. This is stronger than a passed flag alone; it does not mean all source measurements were executed twice.

Memory Aperture makes the field permissions, supplied memory, recorded six-method responses, correctness, paired flips, world patterns and prompt-token costs available in one application. Its finite shutter animation explains client filtering. The distinct released-output section shows author-output aggregates. Neither animation nor a local permission client supplies an unmeasured improvement or a new field-user result.

The current prospective-PhD contact notice asks applicants not to email directly. This project's technical publication does not override that guidance or establish an opening, application, SOP mention, eligibility or invitation. Correspondence is a separate owner decision and is not sent by this workflow.

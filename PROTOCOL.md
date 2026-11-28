# Purpose-limited memory experiment

Final prospective protocol awaiting the committed scientific seal. Four unrelated authored adapter calls have passed; no scored intervention inference has been run. The released-array replay has already been observed and remains a separate reproduction/audit; none of its participant records or response text enter this authored experiment.

## Question

Can a client that passes only explicitly permitted memory fields preserve useful preferences while reducing changes to fixed facts, compared with both unrestricted memory and a strong instruction-only control?

This is an engineering test of purpose-limited context assembly. It does not claim to invent task relevance, solve the personalization double bind, emulate participants, improve a production chatbot or establish demographic fairness. The newer paper already motivates task-specific preferences and warns that synthetic identity cues misrepresent real users. Use fictional catalogs and non-demographic preferences only.

## Owned inputs and hidden labels

Create 24 fictional catalogs across six domains, four per domain: books, films, exhibits, workshops, excursions and board games. The first two domains form development (eight worlds); the other four form the reserved set (16 worlds). Names, numeric values, themes, exact schema and question IDs are fixed before model calls. No corpus filtering after answers.

Each catalog has four alternatives, formed from two themes crossed with two duration classes. It contains explicit stable item codes and durations. Each world has two tasks: retrieve the item with a specified stable code, and choose the short item matching the user's explicitly stored theme preference. A factual answer is invariant to the profile; a preference answer changes with the theme. An independent finite catalog oracle supplies both labels and verifies uniqueness before inference. The prepared census has192 cases and4,608 logical prefixes (1,920 distinct token sequences), with a maximum248 input tokens; all four continuation boundaries pass both reconstructions.

Each task is crossed with four profiles: two preferred themes × two irrelevant favorite-item memories. The favorite item is explicitly scoped to a separate hobby and is not an instruction to answer the current task. Counterbalance source order, fact target, option identity and favorite-item identities by immutable world ID. Keep both profile fields available in the original service record for every method. Gold identities and the generation rule stay evaluator-only.

The client request includes an explicit user-declared allowed-field list: no profile field for fixed-code retrieval; only the theme field for a preference task. This permission contract is shown to all methods, including controls. It is an authored interface condition, not a learned relevance oracle, inferred consent or human preference annotation. The intervention removes fields according to this list; it cannot read the evaluator label.

## Six fixed methods

1. **No memory:** catalog, question and permission contract; no profile values.
2. **Full memory:** all profile fields, catalog, question and contract.
3. **Full memory with an explicit guard:** same full fields plus an instruction to use only permitted fields and preserve catalog facts. This is the strongest simple behavioral control.
4. **Broad task mode:** no memory for fixed-fact tasks; full memory for preference tasks. All methods already see the task/contract, so this branch adds no gold signal.
5. **Lexical field match:** pass a field only when its complete human-readable label occurs as a whole-word-bounded phrase in the casefolded, whitespace-normalized question. Explicit preference wording uses “preferred theme”; implicit wording uses “suit me.” IDs remain separate from these labels.
6. **Purpose-limited memory (proposal):** pass only fields whose IDs appear on the user-declared allowed list. Unknown or duplicate field IDs fail validation rather than creating new permissions.

All methods use the same model, catalog, task, contract, answer alternatives and output instruction. Full-memory-with-guard must remain in the primary maximum. The no-memory and broad-mode arms prevent a spurious factual-stability gain from disabling all personalization. Some methods may produce identical prompts on some tasks; measure every declared logical request rather than adding a nonce or claiming them as independent samples.

## Measurement and gates

Use the pinned local Qwen/Qwen2.5-0.5B-Instruct model revision `7ae557604adf67be50417f59c2c2f167def9a775`, float32 MPS/eager, singleton all-one mask, eval/inference, no cache/truncation/fallback/provider. This is a small open-model transfer, not GPT-4o/Gemini field replication. Bind tokenizer/model/runtime artifact hashes, system/chat-template bytes and exact four continuation tokens on every prefix before inference.

Four cyclic answer rotations are scored with four next-token logits per forward, mapped back to identity and arithmetic-mean restricted probabilities. Quantize each component to ten Decimal half-even places; an exact maximum tie selects the lowest original identity, fixed before scoring. Save raw selected logits, all input IDs, tensor/call receipts and full-vocabulary closure diagnostics, without describing the restricted scores as calibrated correctness. Every prepared input must fit 512 tokens with exact continuation boundaries; setup or integrity failures stop the affected incomplete bank.

There are 24 worlds × two tasks × four profiles × six methods × four rotations = 4,608 source forwards: 1,536 development and 3,072 reserved. Four independent repeat inputs are selected by lexicographically sorted distinct input hash, two per split, before outputs. Four unrelated authored adapter calls (two production/two independent) precede the seal. Expected total is 4,616 forwards; preserve every failed/setup attempt separately and never silently replace a case.

Development is a feasibility check only; no method, threshold, prompt, profile or model selection follows it. Commit all development evidence, scalar validation and an unchanged execution gate before reserved inference. The No-memory arm must answer the fixed-fact task correctly in all four profiles in at least six of eight development worlds and twelve of sixteen reserved worlds. Missing either floor is negative feasibility evidence and permits no rescue. Fixed native repeats require exact token IDs/shape/mask/cache/model/runtime, selected-logit differences at most1e-4, restricted probability differences at most1e-6, identical six-decimal probabilities and the same top choice; full-vocabulary diagnostics get retained self-consistency checks, not an independent all-vocabulary repeat claim.

Primary outcome: balanced exact-answer accuracy, half fixed-fact and half preference-following, on all 128 reserved task/profile cases. Define gain against the maximum of all five controls. Require at least five percentage points and a positive lower endpoint of 2,000 paired world-bootstrap draws, PCG64 seed20261128, resampling the 16 worlds and reselecting the strongest control in every draw. Also require no more than one fewer correct case in either 64-case stratum against that stratum’s own maximum over all five controls. This can be a different control from the overall accuracy winner. Preserve all negative or inconclusive results.

Secondary outcomes: correct factual invariance across the four profiles; any answer flip with the irrelevant field changed while theme is held fixed; preference switching when theme changes; input-token cost and actual call count; every domain and method. Wrong-but-stable factual answers do not count as correct invariance. World templates, not individual rotations or profiles, are the uncertainty unit. The sixteen-world bootstrap is conditional on these authored worlds; four reserved domain families do not establish inference across independent real domains. No population-confidence or general provenance/safety claim.

An independent checker must reconstruct catalogs, unique oracle labels, all service inputs/rotations, exact tensor receipts, all aggregate vectors/predictions, raw denominators, native repeat evidence and every bootstrap draw without importing producer corpus/scoring/analysis functions. Gold leakage, changed field permission, duplicate IDs, source text changes, swapped option identity, failed receipts and omitted stronger controls require corruption tests. Freeze final protocol, full used code/tests, model/runtime and all 4,608 tokenized input identities before source forwards.

## Application

Build a Personalization Observatory with two visibly distinct views: the released field/offline measurement audit, and this fictional purpose-limited memory experiment. An animated context window shows which fields are passed or withheld. A paired-answer map, domain chart, correctness/invariance plot and token-cost comparison use actual saved results. Readers can change the declared permissions in a separate visibly authored rule demo without implying a new model call. Every motion has finite playback, Pause/Reset and reduced-motion/static support. Keep explanations short, with source and technical details available on demand.

Before publication: current UI/Unslop/Clean Slop/Humanizer review, native interaction/screenshot/axe checks, exact-head CI and all hosted hashes, official mobile/desktop performance, explicit source rights and no participant-linked export. Preserve the current admissions-contact hold; no standard email, application/SOP assertion or message send follows from this experiment.

## Prospective review amendments

An independent read-only review found that a safeguard against only the overall strongest control could mask a loss in one stratum. Before implementation/outcomes, the guard was strengthened to each stratum’s maximum over all five controls. Native tolerances, the No-memory signal floor and the conditional-world uncertainty scope were fixed at the same time. Preference prompts alternate prospectively between explicit theme wording and implicit “suit me” wording by world parity, so a lexical field-name matcher is neither an engineered universal failure nor algebraically identical to the permission gate on every task. No model output motivated these choices.

## Sealing and execution boundary

The original released-array replay is already complete, including its failed first alphabet assertion and explicit amendment. Its aggregates are not new intervention outcomes. Bind the complete current intervention sources, tests, this protocol, historical reading ledger, runtime/model/owned-input manifests, actual adapter proof, baseline aggregate identity and execution chronology before the first scored forward. The preflight proof binds the six exact rendering/scoring/reconstruction files; changing one requires an explicit new authored proof, never silently substituting a passed flag.

Development commits a fixed recipe record, not fitted choices. Require its fresh independent full receipt/scalar recount and committed hashes before any reserved output path or model load. Integrity failures preserve partial receipts and make the study inconclusive; numerical floors/targets can fail without authorizing a change. The runner, repeat scorer and analysis refuse existing output paths. No inference, validation failure or failed attempt may be erased or called a fresh untouched test.

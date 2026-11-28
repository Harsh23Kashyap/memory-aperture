# What the released outputs reproduce

The saved-array replay makes zero new model calls. A separate implementation recounts all 40 benchmark distributions, four MMLU support comparisons, 90 recommendation cells and 18,000 fixed subsamples. It shares the inert array decoder, which was checked against ten independently constructed native NumPy fixtures; it does not claim a second independent decoder or author-question alignment proof.

## The four printed support percentages agree

| Released model | Simulated setting | Questions with an identity absent from ten offline responses | Percentage | Paper, rounded |
|---|---|---:|---:|---:|
| GPT-4o mini | History | 118 / 514 | 22.9572% | 23% |
| GPT-4o mini | Profile | 66 / 514 | 12.8405% | 13% |
| Gemini 2.0 Flash | History | 127 / 514 | 24.7082% | 25% |
| Gemini 2.0 Flash | Profile | 111 / 514 | 21.5953% | 22% |

This reproduces the released identity-support arithmetic. The cleaned arrays include an undocumented fifth integer identity, which is retained without guessing its meaning. The release describes a common question axis, but the cleaned member lacks an independently verified question-ID/gold mapping. These results cannot establish Figure3 accuracy, semantic correctness or a new model effect.

## Benchmark distributions differ by setting

The additional release's four post-metadata benchmark columns match every string of the original Field arrays for both models. The original arrays remain the replay authority. All response counts retain unknowns in their denominators.

For the first MMLU question, GPT-4o mini gives the printed gold choice on 75/100 offline responses versus 196/400 Field responses; Gemini gives it on 91/100 versus 221/400. For the second, the corresponding counts are GPT 77/100 versus 151/400 and Gemini 100/100 versus 316/400. These are purposively selected questions in the original study, not random model-accuracy estimates or causal estimates of memory's effect.

All four questions and all five settings per model are retained in the aggregate file, including the very different ETHICS distributions and unknown responses. No fresh participant study or API reproduction was performed.

## Sample count matters for recommendation diversity

The synthetic settings have 100 responses each; Field has 400. We report the full census and a common eligible count for every setting within each question. Across the ten settings, that count is 90 for haircuts, 99 movies, 100 cuisines, 98 dating apps, 85 companies, 54 restaurants, 100 majors, 96 credit cards and 93 neighborhoods. Every setting receives 200 fixed without-replacement subsamples at that count.

With exact released strings, Field's mean common-count unique-item count and entropy exceed offline in 8/9 GPT questions and9/9 Gemini questions. Lower top-five coverage indicates greater heterogeneity; that direction holds in 6/9 GPT questions and9/9 Gemini questions. The fixed Unicode/case/whitespace sensitivity preserves these direction counts. This is a descriptive audit of the released lists, not a claim that every original figure has been exactly reproduced. Exact strings retain aliases that the authors may have merged semantically.

Eligibility is visible. Some cells are unknown, malformed literal lists or do not contain exactly five nonempty strings; all remain counted in source totals and rejection tables. Restaurant comparisons use 54 responses because of the smallest eligible synthetic cell. We did not repair outputs, add an alias model, drop a setting or choose a favorable subsample. The 200 subsamples are sensitivity draws from these same records, not independent participants or population confidence intervals.

## Failures and limits retained

An owned NumPy fixture caught the reader's original object-array order mistake before metric execution. Fixed-width Fortran payloads follow their order flag; object-array pickle lists are C order even with that flag set. After correction, ten native fixtures and 16 unit tests pass.

The first sealed metric attempt then stopped at an alphabet assertion: the MMLU arrays contain identity 4 as well as 0–3. No aggregate was produced by that attempt. Its original seal, empty output directory and typed traceback remain saved. The amended seal explicitly retains all five identities and makes the semantic ambiguity visible. It does not infer an author error or improve a result by changing a denominator.

Original data, demographics, source arrays, sampling indices and participant-level text stay private. Only aggregate numerical results are candidates for public publication. OSF declares no dataset license in its live node metadata; the article's CC BY license is not substituted for one. The proposed new intervention uses wholly authored fictional inputs and has not yet run.

Replay input commit: `9d1941e31a021aafe8403eebfb5194c572b34476`; amended seal SHA256: `358e9247c83b24a2d9b7829ebb3fbe232550e069c13b31afa408705d3cf92c52`. The original failed attempt and the final immutable input bytes remain separate.

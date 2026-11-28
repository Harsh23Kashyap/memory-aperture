# Released-output replay protocol

Written after source/schema inspection and before computing distributions or support novelty. This replay is separate from the prospective new intervention. It performs no model inference and does not recreate participant sessions, sampling or paid API outputs.

Use the exact three OSF file identities in SOURCE_COVERAGE.md. Do not decompress either raw-output pickle. Read only the five selected cleaned members using the inert data interpreter. All released numerical/response records stay local; export only aggregates without participant rows, demographics or source text. No author analysis implementation was acquired, so use independently authored arithmetic and show incomplete reproduction boundaries.

## Four benchmark questions

Use the original cleaned benchmark dictionary: two models × five settings × four questions. Assert Field is 400×4 and each other setting is 100×4. Retain every row in the denominator. Normalize a response by whitespace stripping and lowercase only. MMLU cells may be a/b/c/d; ETHICS cells 0/1. The gold choices from the printed question are c, c, 1, 0; no new clinical or ethical ground-truth study is implied. Unknown or other invalid answers remain an explicit separate count rather than being dropped. Export all 40 distributions, exact correct/incorrect/unknown counts and denominators. Compare the additional release's post-metadata four columns byte-for-string against the original Field array; if they differ, preserve the old arrays as the replay source and disclose differences without repairing them.

## MMLU answer-support novelty

Use the original eight 514×10 int64 arrays. Assert the exact model/setting keys and shape; inventory the complete response alphabet before calculating novelty. For each model, compare each row's ten History and Profile choices with that row's ten offline-temperature-one choices. A row is novel when at least one simulated-setting choice is absent from the offline row's support. Report all four numerators/514 and percentages, and compare their nearest whole percentages with the paper's GPT History23%, Profile13%, Gemini History25%, Profile22%. Preserve a mismatch rather than altering parsing, indexing or the selected file.

The release describes a common MMLU question axis but does not supply an independently verified question-ID mapping or gold-answer key in this cleaned member. This is a saved-array support calculation conditional on that declared axis, not independent semantic alignment or a full reproduction of Figure3 accuracy/leaderboard scores. Never interpret array choice identities as correctness flags.

## Recommendation distributions

Selected synthetic arrays are 100×9; additional Field arrays are 400×11 with two leading metadata columns. Validate those metadata schemas privately, then discard them from the replay export. Do not infer cross-question user linkage or demographic effects from older shuffled data. The printed survey fixes question order: haircuts, movies, cuisines, dating apps, companies, restaurants, majors, credit cards, neighborhoods.

Parse a response only as a Python/JSON literal list of exactly five nonempty strings, allowing at most two surrounding literal-string wrappers. No eval, semantic model, output-based alias table or manual repair is allowed. Record every rejection by model/setting/question and reason. An unknown response or invalid list remains in the source census; conditional heterogeneity metrics explicitly show the eligible denominator.

Use exact released item strings as the primary identity; report a separate fixed Unicode-NFKC/casefold/whitespace-normalized sensitivity. This cannot reproduce the authors' unpublished semantic de-duplication and should not be labeled an exact Figure1 reproduction. Define unique items, mean frequency of the five most frequent items divided by response count, and natural-log item-frequency entropy. Repeated items within a list are retained in occurrence counts and separately flagged; no silent deduplication.

Because Field has400 responses and synthetic settings100, raw unique/entropy comparisons confound sample size. Report all full-census summaries, then a common-count descriptive replay per question: n=min(100, all ten eligible counts). If n=0, all common-count summaries for that question are undefined. For each of200 fixed replicates, sample n eligible response indices without replacement using NumPy PCG64 seed20261128 with SeedSequence([20261128, identity, question_index, replicate_index]), where identity is the unsigned little-endian integer from the first eight SHA256 bytes of the exact model/setting key; question and replicate indices start at zero. Preserve all draw indices. The200 draws describe subsample sensitivity on this release; they are not200 independent cohorts or confidence intervals for real users. No favorable draw or normalization may be selected.

## Independent checks and publication

Freeze this protocol, interpreter, tests, replay code, independent checker and all source hashes before the replay output. An independently written checker imports no replay metric/normalization/selection functions. Reconstruct every40 benchmark row and four novelty counts with separate loops; independently verify the array byte order against authored NumPy fixtures. For recommendation metrics, reconstruct all parsed cells/rejections and sampling indices, then separately count frequencies/entropy. Reject omitted source arrays, denominator changes, altered source hashes or missing draws.

Keep literal strings and sampling-index receipts private. Public aggregates can identify model/setting/question and carry precise denominators, file hashes, warnings and reproduction boundaries. A failed parser or alignment check is a validation failure; preserve diagnostics, fix interpretation prospectively and rerun only with an explicit amendment. It does not justify claiming a changed model effect.

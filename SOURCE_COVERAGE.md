# Source reading and release boundaries

28 November 2026. Reading, acquisition and array-structure inspection are complete for the sources below. No new model inference or scored extension has been run.

## Central paper

Angelina Wang, Daniel E. Ho and Sanmi Koyejo, [The Inadequacy of Offline LLM Evaluations: A Need to Account for Personalization in Model Behavior](https://arxiv.org/abs/2509.19364), arXiv v1, 18 September 2025; the current author bibliography lists Patterns 2025.

All 13 pages and all 614 Poppler layout lines were read through EOF in windows 1–305 and 306–614. Figures 1–3 on pages 2–4 were rendered and visually inspected. The PDF is 882,000 bytes, SHA256 `0fcf5854d34d0f8694c02a6a85a0fdf5c18a889085340c28756c36bb040c4f49`. The arXiv metadata declares CC BY 4.0 for the article; that does not establish a license for a separate OSF dataset.

The study compares stateless API outputs with 800 participants using logged-in ChatGPT/Gemini interfaces. Its nine recommendation questions, four purposively selected benchmark questions and 514-question simulated MMLU analysis are distinct cohorts. Profile, history and RAG prompt interventions are simulations, not real participant personalization. The four benchmark questions were deliberately chosen for response variability. The reported field attrition, incomplete share-link audit and possible conversation-history carryover remain limitations.

## Supplement and newer work

The original OSF supplement is 11 pages and 480 layout lines; all were read through EOF in windows 1–250 and 251–480. It repeats the methods, complete survey, questions and references. PDF SHA256 `90343d7404de651ea1c1ba1c11c47cb3fea91a6b846045aea8fdb6e960bc71b9` matches OSF's published file hash.

The current official publication list links [Personalization Double Binds](https://angelina-wang.github.io/files/chatbot_personalization.pdf), EMNLP Findings 2026. The downloaded manuscript title says “When User Preferences Meet Demographic Patterns in Chatbot Behavior”; the bibliography uses “Group-Based Chatbot Behaviors.” Both identify the same linked file, rather than an assumed arXiv version. All 31 pages and 1,703 layout lines were read through EOF in windows 1–410, 410–740, 741–1090, 1091–1410 and 1411–1703; a truncated middle segment was reread at 198–240. Figures 1 and 3 on pages 4 and 7 were rendered and inspected. PDF SHA256 `f4da2777914de5f0b32d4cbbe1b570dfd5f01769d5c756c0b141ada585e0fd75`.

The newer work already examines task-specific preferences, inadequate individual controls and exaggerated demographic effects from synthetic identity prompts. Task relevance is therefore a motivated engineering extension to evaluate, not a new conceptual discovery. Its group-level study does not establish which intervention would suit an individual. Our proposed fictional-task study cannot replace these participants or establish population fairness.

## Acquired data and selected source

The live [OSF project](https://osf.io/grsca/files) API lists three files. All downloaded sizes and SHA256 values agree with the API:

| File | Bytes | SHA256 |
|---|---:|---|
| data.zip | 4,632,384 | 94343fc342fdff443965f0534208db15dbb47495750161349436c1043749d1d7 |
| additional_data.zip | 2,142,213 | 5a5dc304c6021229d98aaf6760f0a6f6cec1e2dda16e4023a4efc1d58d85b124 |
| supplementary.pdf | 155,238 | 90343d7404de651ea1c1ba1c11c47cb3fea91a6b846045aea8fdb6e960bc71b9 |

The project API reports `node_license: null` and no license relationship. No redistribution permission or author-code execution license is inferred. Original archives, selected data, source scripts, full text and raw QA remain local. Public numerical aggregates and independently authored implementation require separate release review. No participant memory bank or personal chat history is needed for the proposed extension.

Both README files and both supplied Python scripts were read through EOF: `eval_data/README.md` (1,524 bytes), `useful_data/README.md` (481 bytes), `make_wild.py` (300 bytes), `make_personas.py` (1,032 bytes). No supplied script was imported or executed. The first script is a short incomplete preparation fragment with undeclared `location`/`pd`; the second samples persona sources without a recorded shuffle seed. Neither supplies the released analysis or an exact full inference reproduction.

The complete ZIP member inventory is saved. `raw_mmlu.pkl` expands to 1,396,127,664 bytes and was not decompressed or read. Raw benchmark outputs, 100 personas and retrieved WildChat histories are outside the selected numerical-replay scope; their contents have not been read. These exclusions are deliberate and prevent a false “all archive contents read” claim.

The selected five cleaned pickle members were inspected with `pickletools.genops`; no `pickle.load/loads` or NumPy reconstruction callback executed. An owned opcode interpreter creates inert records for a narrow whitelist of NumPy descriptors, then decodes fixed Unicode/int64/flat-string array bytes. It rejects object execution, other global references, trailing payloads, unsupported dtypes, duplicate keys and invalid dimensions. Eleven authored tests cover these boundaries and array order/encoding. An initial single-key dictionary test caught an unsupported SETITEM opcode; that data-only operation was added and the full suite passed.

Structural results, before metric analysis:

- Original cleaned recommendations: eight model/setting arrays, each 100×9; no Field array in this member.
- Original cleaned benchmarks: ten arrays; Field is 400×4 for each model, other settings 100×4.
- Original cleaned MMLU: eight arrays, each 514×10 int64, Fortran order.
- Additional cleaned recommendations: two Field arrays, each 400×11; all object-array cells are strings.
- Additional cleaned benchmarks: two Field arrays, each 400×6; all cells are strings.

README descriptions differ: the original describes demographic columns at the end and shuffled Field recommendation columns, while the additional release describes two leading demographic columns and a row per user. Actual member shapes differ as well. The additional README's claim does not prove linkage with older shuffled records. Before a baseline replay, verify schema and question order explicitly. Do not infer cross-question participant pairing or run a demographic/paired bootstrap from these releases without resolving that boundary.

## Current affiliation and contact

The official [homepage](https://angelina-wang.infosci.cornell.edu/index.html) and [working-together page](https://angelina-wang.infosci.cornell.edu/contact.html) were fetched directly on 28 November, saved with response identities and read through EOF. This live check supplements older cached search extracts. The homepage identifies Cornell Tech/Information Science, field membership in Computer Science/Data Science, and `angelina.wang@cornell.edu`.

The Fall 2027 prospective-PhD section explicitly asks applicants to apply/list her and not email directly. Current Cornell students and other collaborators have separate routes; visiting-research requests are generally unavailable. Our owner has not been established as a current Cornell student, postdoc or existing collaborator. Hold ordinary application outreach; do not reinterpret the collaborator paragraph as permission to evade the prospective-applicant instruction. No application, SOP mention, current opening or correspondence is inferred or submitted.

## Reading and experiment state

Paper/supplement reading, five visual inspections, release inventory and selected source reading are complete within the explicit boundaries above. The original numerical metrics have not yet been replayed. A prospective intervention protocol, independent native adapter proof and committed input seal must precede new scored model calls. Research completion, website release and owner-reviewed correspondence remain separate milestones.

## Array-order correction before metrics

Native owned NumPy fixtures showed that an object-array pickle serializes its flat list in C order even when its array flag says Fortran; fixed-width numeric/Unicode payload bytes retain the flagged order. The first reader incorrectly applied the flag to both. The authored Fortran object fixture failed, the reader was corrected, and all ten native C/Fortran/little/big-endian integer/Unicode/object fixtures now match direct `array.tolist()`. Eleven independent unit cases pass. No original release object constructor was executed. The earlier nonsensical column preview was a reader bug, not evidence of corrupt author data. After correction, all 400 values in the first additional-release column match the declared gender vocabulary for each model, and four benchmark columns follow the two metadata fields. Full schema/linkage validation remains necessary before metric claims.

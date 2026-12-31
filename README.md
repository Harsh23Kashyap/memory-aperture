# Memory Aperture

[Interactive review](https://harsh23kashyap.github.io/memory-aperture/upgraded/)

Live application: https://harsh23kashyap.github.io/memory-aperture/

A small experiment on which memory fields a client should supply, plus an interactive replay of recorded decisions. It follows Angelina Wang and collaborators' work on offline evaluation and personalization.

The proposed permission filter missed the target: 32/128 correct reserved cases versus FullGuard's 53/128. The factual model-signal floors also failed. The application keeps that limitation visible rather than presenting answer stability as an improvement.

The owned study made 4,608 actual Qwen forwards, four fixed independent repeats and four unrelated adapter-fixture calls. A separate zero-new-model-call analysis recounts aggregate statistics from the original released outputs. It is not a reproduction of the original field study or an estimate of real-user effects.

Read FINDINGS.md for the outcome, PROTOCOL.md for the prospective specification, SOURCE_COVERAGE.md for reading/rights boundaries and EXECUTION.md for the original replay amendment and intervention chronology. The full 39-file intervention manifest is freeze.json. Raw participant-linked sources and local QA are excluded from publication.

The website build uses saved native receipts and independent scalar checks, with no new model inference:


For the commands below, first use the isolated research checkout described in the [reproduction guide](presentation/REPRODUCING.md). This branch also contains maintained website and publishing changes.

```sh
python -m website.build
python -m http.server 8830
```

Open website/dist/ on the local server. Reproducing native inference separately requires the recorded model files, runtime and compatible MPS machine; building the page does not reproduce those measurements. QUALITY.md records the actual native checks and first official performance report: mobile 98, desktop 100; other automated categories 100. Spoken screen-reader and device checks remain separate.

Owned code is MIT. Fonts retain their SIL OFL1.1 notices; see website/ASSETS.md.  No university endorsement or research appointment is implied.

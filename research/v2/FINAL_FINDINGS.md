# Verified enhancement findings

The original confirmatory cohort contains 45 fits and 135 accepted windows. The separate sequence-length follow-up contains 27 fits and 54 accepted windows. An independent pilot used three fits and six windows. All accepted follow-up windows used external power and passed energy coverage. The earlier interrupted attempt remains in the raw archive.

## Original paired contrasts at n = 2,048

| Variant versus BERT | Outcome | Mean paired difference | Conditional 95% t interval | Holm-adjusted exact p |
|---|---|---:|---:|---:|
| ALBERT | F1 points | -2.72 | -7.25 to +1.82 | 0.7500 |
| ALBERT | train SoC J | -17.65 | -110.08 to +74.77 | 1.0000 |
| ALBERT | evaluate SoC J | +35.57 | +16.57 to +54.58 | 0.6250 |
| DistilBERT | F1 points | -0.35 | -3.46 to +2.75 | 1.0000 |
| DistilBERT | train SoC J | -374.28 | -491.17 to -257.40 | 0.6250 |
| DistilBERT | evaluate SoC J | -105.01 | -129.11 to -80.90 | 0.6250 |

Intervals condition on the common dataset slice and assume approximately normal paired seed differences. Exact tests use sign symmetry and have coarse resolution with five pairs. All ten adjusted tests and secondary effects are in the paired statistics CSV. The bootstrap that samples unique reviews holds all fits fixed.

## Exploratory sequence-length follow-up

Fits use 512 training reviews, three paired seeds, matched split IDs, one epoch and batch 16. Both train and evaluation caps change. Percentage of tokens retained is the sum of encoded token counts after truncation divided by the original token count, including special tokens. Energy and duration for evaluation are per complete 2,048-review pass. Values below are means unless a standard deviation is shown.

| Model | Cap | Test tokens retained (%) | Positive F1 (%) | Fit (s) | Fit SoC (J) | Test (s/pass) | Test SoC (J/pass) |
|---|---:|---:|---:|---:|---:|---:|---:|
| BERT | 96 | 30.6 | 59.34 ± 7.32 | 21.21 | 152.1 | 24.97 | 166.3 |
| BERT | 128 | 40.0 | 58.52 ± 18.07 | 27.76 | 196.5 | 34.77 | 239.2 |
| BERT | 256 | 66.8 | 79.20 ± 10.06 | 58.27 | 406.2 | 74.73 | 491.6 |
| DistilBERT | 96 | 30.6 | 67.75 ± 7.53 | 7.78 | 124.6 | 8.23 | 150.8 |
| DistilBERT | 128 | 40.0 | 71.67 ± 5.88 | 10.04 | 182.3 | 11.41 | 205.9 |
| DistilBERT | 256 | 66.8 | 78.16 ± 3.53 | 19.94 | 363.6 | 25.70 | 473.7 |
| ALBERT | 96 | 29.8 | 59.37 ± 24.94 | 18.71 | 178.7 | 26.23 | 230.2 |
| ALBERT | 128 | 39.0 | 73.58 ± 9.10 | 24.71 | 265.8 | 34.08 | 362.5 |
| ALBERT | 256 | 65.8 | 79.99 ± 1.97 | 43.03 | 684.4 | 62.81 | 882.5 |

- BERT: 256−96 mean F1 +19.87 percentage points. Paired differences span +16.75 to +23.10 points. Fit/inference time ratios 2.75×/2.99× and SoC energy ratios 2.67×/2.96×.
- DistilBERT: 256−96 mean F1 +10.42 percentage points. Paired differences span +4.88 to +16.38 points. Fit/inference time ratios 2.56×/3.12× and SoC energy ratios 2.92×/3.14×.
- ALBERT: 256−96 mean F1 +20.63 percentage points. Paired differences span +6.99 to +47.42 points. Fit/inference time ratios 2.30×/2.39× and SoC energy ratios 3.83×/3.83×.

Nine fresh 96 anchors were matched to the same historical runs. Largest absolute fresh-minus-historical F1 difference was 0.657 points. Mean fresh/historical timing ratios by model: BERT fit 1.22×, inference 1.19×; DistilBERT fit 0.85×, inference 0.70×; ALBERT fit 1.07×, inference 1.01×. Fresh fits are used for length contrasts. The cohort recorded 0 one-class fits. The verification retained every complete accepted fit.

The scheduler was interrupted after 14 accepted fits. At recovery it was discharging. The remaining attempts resumed on external power, with no duplicate execution of accepted cells. One ALBERT 256-versus-96 pair spans the long pause. The main table retains it and the following sensitivity removes it. The gap rule is a start-time difference over 30 minutes and was set during recovery before its replacement completed.

| Model | Phase | Length | Outcome | All-pair delta | Within-session delta | Same-session pairs |
|---|---|---:|---|---:|---:|---:|
| ALBERT | quality | 256 | F1 (points) | +20.63 | +27.21 | 2 |
| ALBERT | train | 256 | seconds | +24.32 | +28.42 | 2 |
| ALBERT | train | 256 | SoC joules | +505.67 | +453.22 | 2 |
| ALBERT | evaluate | 256 | seconds | +36.58 | +44.02 | 2 |
| ALBERT | evaluate | 256 | SoC joules | +652.33 | +528.75 | 2 |

The 256/96 leading dense MAC ratio is approximately 2.76 on these model widths. Runtime ratios reflect phase boundaries, memory, hardware and kernel behavior. These finite comparisons cannot establish an asymptotic class. Reusing the core test slice makes the length study exploratory.

### Evidence files

- `results/processed/v2/sequence/` contains seed-level scores, telemetry aggregates, pairing, held-out retention, historical-anchor and session sensitivity.
- `results/processed/v2/confirmatory/` contains paired seed intervals, conditional bootstrap, tokenizer collision checks, parameter validation and independent telemetry.
- `figures/v2/` contains vector plots and the technical appendix contains notation and interpretations.

# Pilot feasibility · 12 December 2026

All candidate files used in this pilot were verified against pinned upstream SHA-256 or Git digests. The task heads were newly initialized and the pretrained encoders were fine-tuned. The pilot used held-out official training examples for scoring and did not use official test outcomes. The registry provided two unused alternatives, RoBERTa and MobileBERT, in case one of the three primary candidates failed.

## Hardware and instrumentation

Apple M5 MacBook Air (Mac17,3), 10 CPU (4 performance/6 efficiency), 8 GPU, 16 GiB unified memory, macOS 27.2.1. Roughly 299 GiB was free. Python 3.13.18 was isolated in `.venv`. PyTorch 2.15.0 supported Metal once the process was allowed outside the default workspace sandbox. Six first attempts exited before training in the sandbox; preserved logs explain the failure. The corrected launch needed no administrator credentials. `powermetrics` required superuser access and noninteractive sudo required a password, so it was excluded.

AppleSmartBattery IOKit reads succeeded with signed current in mA and voltage in mV, but the device refreshed a nearly constant reading across many successive 250 ms polls. A defensible battery integral was available in just 1 of the 18 initial-pilot phase windows, so these estimates were unsuitable as the study’s primary energy measure. The preserved `macmon` v0.12.2 probe found nonzero GPU and plausible composite on-chip readings. The worker records every source sample, counter accounting interval and both synchronized boundaries. The on-chip composite is tool-estimated and the GPU domain is integrated using counter-derived interval-average W. Neither represents model-attributed or AC outlet energy.

## Initial pilot · one seed and two fit sizes

| Model | Parameters | Train 32 (s) | Train 128 (s) | Predict 256 after n=128 (s) | Peak sampled MPS driver in n=128 training (GiB) |
|---|---:|---:|---:|---:|---:|
| BERT | 109,483,778 | 1.095 | 5.811 | 2.023 | 3.028 |
| DistilBERT | 66,955,010 | 0.661 | 1.931 | 0.962 | 2.028 |
| ALBERT | 11,685,122 | 1.087 | 3.797 | 2.319 | 2.061 |

These are feasibility observations from one seed and short windows. They were used for operational sizing. Raw data and failed attempts are under `results/raw/pilot/`. The first-run timing includes one-time optimizer/runtime costs. The volume estimates incorporate a 25% reserve.

## Calibration · 256 fit reviews

| Model | Train time (s) | Train composite SoC (J) | Train GPU (J) | Held-out eval total (s) | Eval passes | Eval composite SoC (J) |
|---|---:|---:|---:|---:|---:|---:|
| BERT | 7.269 | 116.714 | 80.106 | 11.187 | 6 | 210.005 |
| DistilBERT | 3.770 | 55.800 | 40.804 | 10.517 | 11 | 194.421 |
| ALBERT | 7.058 | 109.658 | 80.869 | 11.453 | 5 | 198.169 |

All six windows had full telemetry coverage. Duration and energy for inference should be compared per pass because the models completed different numbers of passes. The quiet calibration GPU baseline averaged roughly 0.04–0.05 W. Across two new processes BERT produced the same ordered IDs, labels, and predictions with the same seed. Maximum absolute logit difference was 3.28e-6 and maximum optimizer-step loss difference was 1.79e-7. `calibration_repeatability.json` and the raw directories preserve these checks. Each calibration showed finite losses and an observable weight change in the head and encoder. The designed 512/1,024/2,048 fits, fixed 2,048 test slice, and five paired seed blocks were locked before official test scoring.

The battery-only matrix later paused after the Mac switched supply mid-attempt. The separate external-power recovery is documented in `coordination/RUN_LOCK_AC_AMENDMENT.md`. The complete cohort uses only one supply regime.

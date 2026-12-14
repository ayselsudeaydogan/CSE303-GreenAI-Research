# Experiment manifest and evidence boundaries

| Cohort | Setting | Planned evidence | Scientific role |
|---|---|---:|---|
| `core_ac` | AC, BERT / DistilBERT / ALBERT, n=512/1024/2048, cap 96, seeds 11/23/37/53/71 | 45 fits, 135 windows | Original confirmatory comparison |
| `core` | Original conditions on battery, interrupted power transition | Four accepted battery fits and one mixed-power attempt | Historical, separate from the AC confirmatory comparison |
| `pilot`, `calibration*` | Preliminary feasibility, same-seed and power checks | See each cohort's immutable config and scheduler | Methodological checks |
| `sequence_pilot_256` | AC, 128 fit reviews and 256 training-only validation reviews, seed 901, cap 256 | Three fits, six windows | Held-out pilot before the follow-up |
| `sequence_96_ac`, `sequence_128_ac`, `sequence_256_ac` | AC, n=512, 2,048 original test IDs, seeds 11/37/71, cap varied, batch 16, one epoch | 27 fits, 54 windows | Exploratory intervention, fresh 96 anchors |

The worker and logging definitions are identical between the original AC cohort and the sequence study. The config snapshots stay in each raw cohort. Check `configs/assets.json` and `configs/asset_checksums.json` for dataset and checkpoint revisions and checksums. All supplementary raw records include attempted cells and recorded config, split indices and hashes, preprocessing token lengths, losses, logits, telemetry, phase timestamps and provenance. Only accepted complete cells contribute to the processed tables.

The immutable supplementary dispatch order lives in `configs/sequence_design.json` and its raw copy. Scheduler replay messages during resume do not indicate re-execution. Use each cohort's scheduler and attempt directories to identify actual runs. The original supplementary process stopped in ALBERT at cap 256, seed 37. Fourteen completed fits were accepted. The checkpoint pause ended when external power was confirmed before resuming, and the interrupted attempt was retained. `session_sensitivity.csv` distinguishes paired effects that span a start-time gap greater than 30 minutes. It is a sensitivity analysis, with the delayed pair kept in the overall results.

All 27 exploratory fits and 54 windows completed and passed energy and identity validation at 23:33 TRT. The three-model pilot separately passed three fits and six windows. The original 45 fits and 135 windows remained unchanged. One mitigated interrupted attempt is not an accepted fit. This event and the scheduler’s continuation were independent of model outcomes.

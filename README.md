# Time, Memory, Energy and F1 of BERT, DistilBERT and ALBERT for IMDb Sentiment Classification

**CSE303 Algorithm Analysis course project · Research release v2.1**

**Authors** [Aysel Sude Aydoğan](https://github.com/ayselsudeaydogan) and [Fatma Begüm Erdemir](https://github.com/begumerdemir)  
**Affiliation** Department of Software Engineering, Faculty of Engineering and Natural Sciences, Istanbul Health and Technology University, Istanbul, Türkiye

[Read the manuscript](CSE303_GreenAI_v2_1.pdf) · [Download the PDF](https://github.com/ayselsudeaydogan/CSE303-GreenAI-Research/releases/download/v2.1/CSE303_GreenAI_v2_1.pdf) · [Download the complete public course ZIP](https://github.com/ayselsudeaydogan/CSE303-GreenAI-Research/releases/download/v2.1/CSE303_Course_v2_1_public.zip) · [Release v2.1](https://github.com/ayselsudeaydogan/CSE303-GreenAI-Research/releases/tag/v2.1)

## Research question

How do executed depth and parameter sharing affect the computational cost of fine-tuning and running Transformers for IMDb sentiment classification? This project reports complexity, time, memory, estimated energy, and classification performance. Measurements distinguish training from batched inference and compare all three models on the same Apple M5 host.

## Main findings

The confirmatory study contains 45 fits and 135 accepted measurement windows. At 2,048 training reviews, DistilBERT used **48.9% less estimated on-chip energy to fit** and **49.3% less per inference pass** than BERT. Mean positive-class F1 was 81.46% for DistilBERT and 81.81% for BERT, a paired mean difference of −0.35 percentage points. ALBERT used approximately 89% fewer parameters than BERT, with 26.6% longer inference time per pass at the largest training size. These comparisons reflect the tested workload and measurement scope.

A separate exploratory study used 27 fits and 54 accepted windows to compare 96, 128, and 256 padded token positions with 512 training reviews and three paired seeds. The 256-token condition improved mean F1 relative to 96 tokens for all three models and increased inference energy. Both training and evaluation caps change in this study. The [findings and sensitivity analysis](research/v2/FINAL_FINDINGS.md) document the interrupted run and the cross-session ALBERT comparison.

## Figures

![Mean F1 and measured training costs across three IMDb training sizes](figures/training_scaling.svg)

*Confirmatory training-size comparison. Models use the same held-out test slice. Error bars show sample standard deviations across five paired seeds.*

![Quality, token retention, runtime, throughput, and estimated SoC energy across 96, 128, and 256 token positions](figures/v2/sequence_quality_cost.svg)

*Exploratory sequence-length comparison. Thin lines connect a seed. Markers and error bars give means and sample standard deviations.*

See [all research figures](figures/) for inference scaling, memory, paired effects, and the energy–F1 comparison, and the [technical appendix](research/v2/SEQUENCE_TECHNICAL_APPENDIX.pdf) for derivations and methodological details.

## Repository contents

| Path | Contents |
|---|---|
| [`src/`](src/) | Fine-tuning, inference, data splitting, and telemetry code |
| [`experiments/`](experiments/), [`configs/`](configs/), [`tests/`](tests/) | Run orchestration, pinned assets, numerical analysis, plotting, and regression tests |
| [`results/raw/`](results/raw/) | Archived measurement traces, phase boundaries, logits, and run provenance |
| [`results/processed/v2/`](results/processed/v2/) | Validated confirmatory and exploratory results, including per-seed effects |
| [`protocol/`](protocol/), [`research/v2/`](research/v2/) | Experimental design, audit, derivations, and reproduction instructions |
| [`paper/`](paper/) | Editable sources and figures for the six-page IEEE manuscript |

## Reproduce the analysis

Use Python 3.13 and the exact package versions in [`requirements.lock`](requirements.lock). From the repository root:

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock
python -m unittest discover -s tests -q
python -m experiments.analyze --out results/processed/v2/confirmatory
python -m experiments.enhanced_statistics
python -m experiments.analyze_sequence
python -m experiments.plot_enhancement
```

These analysis commands read the archived measurements. The [reproducibility guide](research/v2/REPRODUCE_V2.md) explains the additional pinned inputs required for the independent data audit and hardware reproduction, including supported Metal/MPS and the telemetry tool. Always use a separate output directory when rerunning benchmarks. The [experiment manifest](protocol/EXPERIMENT_MANIFEST.md) documents the primary, pilot, interrupted, and exploratory cohorts.

## Measurement scope

Energy figures are estimated SoC joules for synchronized measurement windows. The GPU channel is included in the SoC estimate and is also reported separately. The five confirmatory seed pairs and one test slice support conditional comparisons. They do not establish model equivalence or generalize to other machines, datasets, or sequence lengths.

The public release preserves the reviewed manuscript, research measurements, and figures. The release page includes archive checksums and the verification record.

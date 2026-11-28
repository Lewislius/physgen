---
pretty_name: PhysResponse
license: cc-by-nc-4.0
language:
- en
- zh
tags:
- physics
- simulation
- video-generation
configs:
- config_name: videos
  data_files:
  - split: train
    path: indexes/videos_train.parquet
  - split: ood1_holdout
    path: indexes/videos_ood1_holdout.parquet
  - split: ood2_holdout
    path: indexes/videos_ood2_holdout.parquet
  - split: protected
    path: indexes/videos_protected.parquet
  default: true
- config_name: train_unique_declared_triplets
  data_files:
  - split: train
    path: indexes/videos_train_unique_declared_triplets.parquet
- config_name: prompts
  data_files:
  - split: short
    path: indexes/prompts_short.parquet
  - split: standard
    path: indexes/prompts_standard.parquet
  - split: detailed
    path: indexes/prompts_detailed.parquet
  - split: short_spatial
    path: indexes/prompts_short_spatial.parquet
- config_name: core100
  data_files:
  - split: id_test
    path: releases/physedit/core100/core100_id_test.parquet
  - split: ood1_test
    path: releases/physedit/core100/core100_ood1_test.parquet
  - split: ood2_test
    path: releases/physedit/core100/core100_ood2_test.parquet
- config_name: generations
  data_files:
  - split: catalog
    path: indexes/generations.parquet
- config_name: extra1200
  data_files:
  - split: primary
    path: indexes/extra1200_human_annotations.parquet
- config_name: hpa
  data_files:
  - split: direct
    path: indexes/hpa_hpa_direct.parquet
  - split: review
    path: indexes/hpa_hpa_review.parquet
  - split: verified
    path: indexes/hpa_hpa_verified.parquet
  - split: clock
    path: indexes/hpa_hpa_clock.parquet
- config_name: core4000
  data_files:
  - split: primary
    path: indexes/core4000.parquet
- config_name: finetune1600
  data_files:
  - split: primary
    path: indexes/finetune1600.parquet
- config_name: physinone800
  data_files:
  - split: primary
    path: indexes/physinone800.parquet
- config_name: hpa_disagreement
  data_files:
  - split: primary
    path: indexes/hpa_disagreement.parquet
- config_name: hpa_pairacc_gap
  data_files:
  - split: primary
    path: indexes/hpa_pairacc_gap.parquet
---

<p align="center">
  <img src="./assets/physresponse-logo.png" width="420" alt="PhysResponse">
</p>

<h1 align="center">Probing the Physics of Video Generation<br>with Controlled Interventions</h1>

<p align="center"><img src="./assets/logos/universities-row.png" width="440" height="51" alt="Sun Yat-sen University, MBZUAI, and The Hong Kong University of Science and Technology"></p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.24419">arXiv</a>
  &nbsp;·&nbsp; <a href="https://github.com/aliensco/PhysResponse">GitHub</a>
  &nbsp;·&nbsp; <a href="#explore-the-dataset">Dataset</a>
  &nbsp;·&nbsp; <a href="#download-a-model-output">Quickstart</a>
</p>

PhysResponse tests whether video generators respond to controlled changes in gravity, friction, and initial speed. It evaluates the effective physical parameters recovered from motion and the event outcomes on either side of a critical transition.

| Simulation videos | Interaction types | Prompt bindings | Downloadable model outputs |
| :---: | :---: | :---: | :---: |
| **72,000** | **20** | **288,000** | **5,200** |

## One scene, two physical outcomes

<p align="center">
  <img src="./assets/core100-t09-boundary.jpg" width="760" alt="Core100 reference frames showing a book staying on the stack at 3.71 m/s² and landing on the table at 9.81 m/s²">
</p>

*Core100 reference cases T09_C02 and T09_C03. The upper book stays on the stack at 3.71 m/s² and lands on the table at 9.81 m/s².*

## Explore the dataset

| Collection | Contents | Where to start |
|---|---|---|
| Simulation | Training, out-of-distribution, and protected splits | `videos` configuration |
| Prompts | Four simulation prompt variants. See the naming note below. | `prompts` configuration |
| Core100 | 100 evaluation cases with conditioning frames and known physical parameters | [Core100 files](./releases/physedit/core100/) |
| Model outputs | 13 model variants with 400 videos each | [Generation index](indexes/generations.parquet) |
| Human judgments | 9,024 annotation tasks across the benchmark and follow-up batches | [Annotation inventory](core100/evaluation/ANNOTATION_SUMMARY.json) |

The [file manifest](MANIFEST.json) records the release scope and source revisions.

**Prompt formats.** Core100 uses Short, Standard, Detailed, and Concat. The 288,000 simulation prompt bindings include Short Spatial as their fourth variant. Core100 Concat prompts are stored separately in `core100/generations/prompts/concat/` (100 prompts).

## Download a model output

Install `huggingface_hub` and `datasets`. Use the same revision for the index and video. Pin the commit SHA for reproducibility.

```python
from datasets import load_dataset
from huggingface_hub import hf_hub_download

repo = "aliensco2025/PhysResponse"
revision = "main"
rows = load_dataset(repo, "generations", split="catalog", revision=revision, streaming=True)
row = next(iter(rows))
video = hf_hub_download(repo, row["file_name"], repo_type="dataset", revision=revision)
```

## Benchmark and download scope

The complete benchmark snapshot contains 7,600 model outputs. This download snapshot includes 5,200. The other 2,400 are archived separately pending applicable distribution permissions. The annotation tables retain the original judgments, including rows whose videos are withheld. A null `media_path` indicates that the annotation row has no downloadable video in this snapshot.

The evaluation package preserves the frozen 51-pair endpoint judgments. Download [the scorer](core100/evaluation/score_pairs.py), [endpoint labels](core100/evaluation/pair_endpoints.jsonl.gz), and [expected scores](core100/evaluation/expected_pair_scores.csv) into the same directory to reproduce PairAcc, Coverage, VPSR, and effective counts from saved judgments.

```sh
python -m pip install numpy
python score_pairs.py --input pair_endpoints.jsonl.gz --expected expected_pair_scores.csv --output scores.csv
```

## Access and licensing

PhysResponse licenses its project-owned simulation data, prompts, and annotations under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Please credit the PhysResponse authors and indicate any changes. Third-party model outputs and assets retain their applicable upstream terms. The dataset license covers only rights held by the project.

## Citation

Please cite [PhysResponse](https://arxiv.org/abs/2611.24419) when using the dataset or benchmark.

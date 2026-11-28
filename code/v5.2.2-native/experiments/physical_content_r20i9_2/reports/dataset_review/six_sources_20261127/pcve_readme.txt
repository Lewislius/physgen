# PCVE-RigidBench

[![Huggingface Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Huggingface-Dataset-yellow)](https://huggingface.co/datasets/ccmoony/PCVE-RigidBench)
[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://videophysedit.github.io)
[![arXiv Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b)](https://arxiv.org/abs/2609.35134)
[![Project Code](https://img.shields.io/badge/Project-Code-black?logo=github)](https://github.com/Hammour-steak/VideoPhysEdit)

A benchmark for evaluating physics-aware video editing models on rigid-body
interactions. All benchmark data — videos, ground-truth trajectories, and edit
manifests — are produced entirely from simulation (PyBullet + Blender Cycles),
not captured from the real world. 3D scene and object assets are sourced from
[Sketchfab](https://sketchfab.com) under Creative Commons licenses; render-time
PBR textures and HDRIs come from [Poly Haven](https://polyhaven.com) and
[ambientCG](https://ambientcg.com) under CC0 licenses.

The repository contains two parts:

1. **Benchmark construction** (`scripts/`) -- PyBullet simulation + Blender
   Cycles rendering to produce deterministic physical-interaction videos and
   matching ground-truth trajectories.
2. **Evaluation harness** (`eval/`) -- run a baseline model over the benchmark,
   then score its outputs with perceptual metrics (PSNR, SSIM, LPIPS, CLIP,
   FVD) and physics-grounded metrics (Physical Edit Score, Trajectory Error,
   Mask IoU).

**Physical Edit Score (PES)** measures how much of the intended physical change
a model captures relative to copying the source unchanged.
[Metric definition](#physical-edit-score) · [Benchmark results](#results)

## Qualitative Cases

Each case pairs the same source scene with a controlled intervention and its
physically simulated counterfactual. The examples below cover every supported
edit type: mass, friction, restitution, initial velocity, ADD, and DELETE.

<table>
<tr>
<th colspan="2">🎳 Mass · <code>SET pins.mass TIMES 25</code> — pins remain upright</th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/32b5fc7e-1192-4a63-ba36-62c6d31256ba" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/cd7ae6ff-4038-4c04-8ea6-2608aae2c3de" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
<tr>
<th colspan="2">🧊 Friction · <code>SET ball.friction TIMES 0.3</code> — crosses the rug</th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/f6766190-49fc-4446-bd53-4771725f52dd" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/fd27aeb6-e311-4922-b138-44118881cb26" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
<tr>
<th colspan="2">🏀 Restitution · <code>SET ball.restitution TIMES 1.2</code></th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/17ec37cd-1061-41f4-890d-b476394de71a" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/27d706c2-68f9-4348-9276-63a7cad0b8f6" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
<tr>
<th colspan="2">💨 Initial velocity · <code>SET can.initial_velocity TIMES 0.25</code> — chain never starts</th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/ad76cd76-a1cd-470d-92d1-978d99f73925" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/3defe394-b572-40ad-9ef0-6652cb8ce168" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
<tr>
<th colspan="2">🥌 ADD · <code>ADD blue_stone BETWEEN red_stone AND yellow_stone AT MIDPOINT</code></th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/8b85bf5e-ae67-4c33-b2dc-d0e7e455a0fd" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/21786357-f193-4431-8951-04fe8f4cb652" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
<tr>
<th colspan="2">🧱 DELETE · <code>DELETE domino_2</code></th>
</tr>
<tr>
<td align="center"><b>Source</b><br>
<video src="https://github.com/user-attachments/assets/bbec6dd6-c90c-4380-b207-bdb8716c2e4b" controls autoplay loop muted playsinline width="400"></video>
</td>
<td align="center"><b>Edited Ground Truth</b><br>
<video src="https://github.com/user-attachments/assets/f092139b-5d1c-4d23-8d32-b51f59a3f87c" controls autoplay loop muted playsinline width="400"></video>
</td>
</tr>
</table>

## Repository Layout

```
├── scripts/                    # Benchmark construction
│   ├── build_benchmark.py      # Build the full benchmark manifest
│   ├── pcve_edit_dsl.py        # Edit DSL: property changes, ADD/DELETE
│   ├── pcve_timed_edits.py     # Timed edits (AT FRAME n)
│   ├── download_render_assets.py
│   ├── <scene_name>/           # Per-scene simulation + render scripts
│   └── ...
├── eval/                       # Evaluation harness
│   ├── run_example.sh          # Generate + score one baseline, end to end
│   ├── run_baseline.py         # (source, prompt) -> prediction.mp4
│   ├── compute_metrics.py      # prediction vs ground-truth -> metrics
│   ├── baselines/              # Baseline model wrappers
│   │   ├── wan_vace.py         #   Wan 2.1 VACE-14B
│   │   ├── ditto.py            #   Ditto
│   │   ├── void.py             #   VOID
│   │   └── no_edit.py          #   No-edit control (copies source)
│   ├── metrics/                # Metric implementations
│   │   ├── perceptual.py       #   PSNR / SSIM / LPIPS / CLIP
│   │   ├── fvd.py              #   Fréchet Video Distance
│   │   ├── physics.py          #   Per-object trajectory error
│   │   ├── traj_lib.py         #   GT normalisation, projection, error
│   │   ├── grounded_sam2_tracker.py  # GroundingDINO + SAM2 tracking
│   │   ├── text_prompts/       #   One English phrase per GT object
│   │   └── gt_tracks_gsam2/    #   Cached reference + source tracks
│   └── requirements.txt
├── videos/                     # Source + edited render outputs
└── requirements.txt            # Benchmark construction deps
```

## Benchmark Construction

The benchmark covers 20 rigid-body scenes (ball impact, drop, rebound,
incline, domino chain, bowling, curling, pool collision, etc.) with 129 edit
cases across five physical properties: **mass**, **friction**, **restitution**,
**initial velocity**, and **presence** (ADD/DELETE).

### Prerequisites

- Python 3.10+
- Blender 3.6 LTS (with Cycles)
- PyBullet

```bash
pip install -r requirements.txt
python scripts/download_render_assets.py
```

### Build the benchmark

```bash
python scripts/build_benchmark.py \
  --out-root /path/to/pcve_benchmark_v1 \
  --resolution 1280 720 --fps 24 --duration-sec 8 \
  --samples 32 --device auto
```

## Evaluation

### Setup

```bash
cd eval
pip install -r requirements.txt
```

For model-specific dependencies (e.g. Wan VACE, Ditto, VOID), see
[eval/README.md](eval/README.md).

### Evaluated Models

| Model | Reference | Scope in this benchmark |
|-------|-----------|-------------------------|
| Wan 2.1 VACE-14B | [VACE: All-in-One Video Creation and Editing (ICCV 2025)](https://arxiv.org/abs/2503.07598) | SET, ADD, and DELETE edits |
| Ditto / Editto | [Scaling Instruction-Based Video Editing with a High-Quality Synthetic Dataset (CVPR 2026)](https://arxiv.org/abs/2510.15742) | SET, ADD, and DELETE edits |
| Seedance 2.5 | [Seedance](https://seedance.ai) (ByteDance, commercial API, video-edit mode) | SET, ADD, and DELETE edits |
| MiniMax Hailuo H3 | [MiniMax Hailuo](https://hailuoai.video) (commercial API, video-edit mode) | SET, ADD, and DELETE edits |
| VOID | [VOID: Video Object and Interaction Deletion (ECCV 2026)](https://arxiv.org/abs/2604.02296) | DELETE edits only |

### Run a baseline

`eval/run_example.sh` wraps both steps with the generation settings the
reported numbers were produced with. Paths resolve relative to the repo, so it
runs from anywhere:

```bash
cd eval
./run_example.sh no_edit         # no model, no GPU -- checks the wiring first
./run_example.sh wan_vace_14b    # the real thing
GPU=2 ./run_example.sh ditto --limit 5
```

Set `BENCH` if the benchmark does not live at `<repo>/pcve_benchmark_v1`.
Anything after the baseline name is passed through to `run_baseline.py`.

The two underlying commands, if you would rather drive them yourself:

```bash
BENCH=/path/to/pcve_benchmark_v1

# Generate predictions
python run_baseline.py --benchmark-root $BENCH \
    --baseline wan_vace_14b \
    --prompt-flavor quantitative --prompt-lang en \
    --skip-existing

# Score predictions
python compute_metrics.py --benchmark-root $BENCH --baseline wan_vace_14b
```

Outputs are written to `{benchmark_root}/predictions/{baseline}/`:

```
predictions/wan_vace_14b/
├── videos/{scene}/{case_id}.mp4
├── metrics.json          # per-case + aggregate
├── metrics.csv           # flat table for pandas
└── metrics_objects.csv   # per-object breakdown
```

### Metrics

| Category | Metrics |
|----------|---------|
| Perceptual | PSNR, SSIM, LPIPS, CLIP similarity, FVD |
| Physics | Physical Edit Score (**PES**) ★, Trajectory Error (**TE**), Mask IoU |

★ **New in this benchmark.**

Existing video-editing and video-generation benchmarks measure trajectory error
in absolute pixel distance, but a raw number like "67 px" is uninterpretable on
its own: edits in this benchmark produce physical changes ranging from 15 px to
5900 px, so the same pixel count is a near miss in one scene and a total failure
in another. More fundamentally, absolute trajectory error cannot answer the
question a physics-editing benchmark is designed to ask: *did the model
understand the edit?* A model that ignores the instruction and copies the source
video scores zero trajectory error on every object the edit does not move --
which is most of them -- and its aggregate looks deceptively low.

**Physical Edit Score (PES)** addresses both problems. It normalises each
object's trajectory error against a *null baseline*: the error a model would
incur by reproducing the source clip unchanged. The null baseline is measured
the same way as the prediction (tracked centroid vs edited-reference centroid),
so the division is a fair like-for-like comparison. The result is a
dimensionless ratio that is directly comparable across edits of very different
magnitudes, and that reads as the fraction of the intended physical change the
model actually captured.

The three physics metrics answer different questions:

| Metric | What it tells you | Better |
|--------|------------------|--------|
| **Physical Edit Score (PES)** ★ | How much of the intended physical change did the model capture? | ↑ Higher; 1 is perfect, 0 means the model ignored the edit |
| **Trajectory Error (TE)** | Does the object move as it should after the edit? | ↓ Lower; 0 is perfect motion |
| **Mask IoU** | Does the object occupy the right pixels, with the right boundary? | ↑ Higher; 1 is identical masks |

<a id="physical-edit-score"></a>

#### Physical Edit Score (PES) ★

A physics edit changes how objects move. The *null baseline* -- copying the
source clip unchanged -- represents a model that ignores the edit entirely;
its trajectory error against the edited ground truth measures the full size of
the intended physical change. **PES** is the fraction of that change the model
actually captures. **Higher is better.**

$$
\mathrm{PES} = \max\left(1 - \frac{\sum_{o \in \mathcal{O}} \mathrm{TE}_o^{\mathrm{pred}}}{\sum_{o \in \mathcal{O}} \mathrm{TE}_o^{\mathrm{null}}}\, -1\right)
$$

$\mathrm{TE}_o^{\mathrm{pred}}$ and $\mathrm{TE}_o^{\mathrm{null}}$ are
object $o$'s trajectory errors against the edited reference for the prediction
and source clip, respectively. Errors are summed **before dividing**, so
objects with tiny baseline errors do not dominate through their individual
ratios.

Two conventions keep the aggregate meaningful:

- **$\mathcal{O}$ excludes objects the edit barely moves.** A null error below
  the tracker's own accuracy against the simulator (0.03 radii median, 0.22 at
  p90) makes the quotient a measurement of tracking noise: a static object with
  a 0.08 px null nudged 9.8 px scores $-122$. Objects under the floor
  (`PES_NULL_FLOOR_RADII = 0.05`, never below 1 px) are dropped from both sums
  and flagged `pes_eligible = False`; their own errors are still reported.
- **Per-video PES is clamped at $-1$ before averaging, so that reward and
  penalty share a scale.** The upside is bounded by construction: a model
  cannot do better than reproducing the edited reference, which caps the score
  at $+1$. The downside has no such cap -- a prediction can place an object
  anywhere, and a lost track is charged its distance to the image boundary,
  which in radii reaches three figures for a small object. Left unbounded, one
  failed video can outweigh an arbitrary number of successful ones and the
  mean stops describing the method. Clamping at $-1$ makes one complete
  failure cancel exactly one complete success, so the average reads as a
  balance of the two. `pes_raw` keeps the unclamped value for inspection.

**Interpreting the score:**

| PES | Meaning |
|-----|---------|
| **1.0** | The prediction's trajectories match the edited ground truth perfectly -- the model fully captured the physical change. |
| **0.0** | The prediction is no better than copying the source unchanged -- the model ignored the edit instruction entirely. |
| **< 0** | The prediction is *worse* than doing nothing -- the model moved objects in the wrong direction or introduced spurious motion. |
| **-1.0** | The reported floor. |

For example, if copying the source gives a total TE of **100 px** across all
objects (the full size of the edit's physical effect) and the model's prediction
reduces that to **25 px**, then $\mathrm{PES} = 1 - 25/100 = 0.75$: the model
captured **75%** of the intended physical change.

#### Trajectory Error (TE)

Measures the difference in object motion after aligning each trajectory to its
own anchor position. **Lower is better.**

$$
d_t = \left\| \left(\mathbf{p}_t - \mathbf{p}_a\right) - \left(\mathbf{r}_t - \mathbf{r}_a\right) \right\|_2
$$

Here $\mathbf{p}_t$ and $\mathbf{r}_t$ are the predicted and edited-reference
centroids in pixels, tracked by GroundedSAM2. The anchor $a$ is the first valid
tracked frame at or after the seed that passes the reference visibility gate.
Subtracting each path's anchor removes constant positional offsets introduced by
tracking on two different videos.

The per-object mean error over scored frames $\mathcal{T}$ is:

$$
\mathrm{TE} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} d_t
$$

For example, moving 80 px right when the reference moves 100 px right gives
a **20 px** error at that frame. Per object the mean is `disp_mean_px`; the
reported per-video aggregate is `traj_px`, with the null baseline in
`traj_null_px`.

Reference frames where the object is off-screen or clipped are excluded.
For a lost prediction track while the reference remains fully visible, $d_t$
is replaced by the reference's distance to the nearest image edge as a penalty.

#### Mask IoU

Measures spatial overlap between the predicted and edited-reference object
masks. **Higher is better.**

$$
\mathrm{IoU}_t = \frac{\left|M_t^{\mathrm{pred}} \cap M_t^{\mathrm{ref}}\right|}{\left|M_t^{\mathrm{pred}} \cup M_t^{\mathrm{ref}}\right|}
$$

$$
\mathrm{MaskIoU} = \frac{1}{|\mathcal{T}|} \sum_{t \in \mathcal{T}} \mathrm{IoU}_t
$$

$M_t^{\mathrm{pred}}$ and $M_t^{\mathrm{ref}}$ are the two masks at frame $t$;
$\cap$ counts shared pixels, $\cup$ counts pixels covered by either mask, and
$\mathcal{T}$ contains this object's scored frames. The case score averages
the available per-object scores.

For example, **5,000 shared pixels / 15,000 covered pixels** gives an IoU of
**0.33**. A score of **0** means no overlap; **1** means identical masks.
This captures absolute position and object boundaries that displacement alone
cannot assess.

See [eval/README.md](eval/README.md) for more details on tracking, seeding,
and per-object scoring.

## Results

Five methods, seeded at 42, driven by the quantitative English instruction.
Lower is better for TE, LPIPS and FVD; higher is better for PES, PSNR, SSIM,
CLIP and mask IoU. Full protocol and per-case numbers in
[pcve_results.md](pcve_results.md).

### Full benchmark (129 videos)

| Method | PES ↑ | TE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP ↑ | FVD ↓ | Mask IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *No-edit (copy source)* | *0†* | *143.13* | *31.23* | *0.974* | *0.036* | *0.957* | *249.68* | *0.289* |
| VACE | **-0.042** | 146.26 | 14.06 | 0.728 | 0.447 | 0.795 | 1184.37 | **0.273** |
| Ditto | -0.120 | 149.94 | 22.07 | 0.812 | 0.206 | 0.850 | 551.14 | 0.264 |
| MiniMax H3 | -0.096 | 152.00 | 24.87 | 0.870 | 0.127 | 0.906 | **246.45** | 0.250 |
| Seedance 2.5 | -0.087 | **144.99** | **28.85** | **0.928** | **0.080** | **0.932** | 246.67 | 0.231 |

The first row is the control, not a method: it returns the source clip
unedited. It beats every method on all four frame-level metrics, which is the
point of including it -- an edit changes a small part of the frame, so not
changing anything is already close to the reference. Bold marks the best
*method* in each column.

† PES is 0 for the control by definition rather than by measurement: PES is
`1 - TE_pred / TE_null` and `TE_null` *is* this row's trajectory error, so the
ratio is 1 and the score is 0 for any benchmark. Every other number in the row
is measured.

### Removal subset (30 videos)

Every `DELETE` edit in the benchmark. Each removes a single object: 22 for the
whole clip, 8 from a given frame onwards.

| Method | PES ↑ | TE ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIP ↑ | Mask IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| *No-edit (copy source)* | *0†* | *140.52* | *29.86* | *0.972* | *0.044* | *0.941* | *0.317* |
| VACE | -0.001 | 140.72 | 12.34 | 0.651 | 0.503 | 0.762 | 0.307 |
| Ditto | -0.041 | 153.98 | 21.13 | 0.805 | 0.246 | 0.790 | 0.255 |
| MiniMax H3 | 0.383 | 96.24 | 25.23 | 0.889 | 0.104 | 0.914 | **0.361** |
| Seedance 2.5 | 0.290 | 106.76 | 27.86 | 0.892 | **0.085** | **0.927** | 0.245 |
| VOID | **0.394** | **84.07** | **29.22** | **0.914** | 0.168 | 0.862 | 0.314 |

## License

Code in this repository is released under the MIT License.
The benchmark data on Hugging Face follows its own license terms.

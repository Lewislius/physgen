---
license: MIT License
tags:
- world-model
- physics
- unreal-engine
- multimodal
language:
- en
---

# PhysEditWorld — camera fix

This branch provides the camera-repaired replacement for all **6,560 samples** in `0826-part2`. Original eight-digit sample IDs, scene/action identities, input replay and physical configurations are preserved. This is a replacement release, not 6,560 additional independent samples.

Branch: `0917-camera-fix`  
Data directory: `0917-camera-fix/`

Camera-fix dataset release. See the contents and replacement mapping below.

## Contents

| Item | Count / format |
| --- | --- |
| Samples | 6,560 |
| RGB videos | 52,480 MP4 |
| Cameras per sample | 8 |
| Video specification | 1280 × 720, 30 fps |
| Frame metadata files | 6,560 CSV |
| Time/event metadata files | 6,560 CSV |

The eight views of each sample come from the same replay: `FW`, `BK`, `LF`, `RT`, `FP`, `TP`, `FL`, and `FR`. Camera adaptation prioritizes usable first-person and third-person views. Validation checks file integrity, video specifications, frame coverage and the association between actual input events, frame/time metadata and original replay/physics provenance. These checks are not a claim of exhaustive visual review.

## Unchanged release layout

```text
0917-camera-fix/
  Details.json
  Video/<sample_id>/
    BK_Camera.mp4
    FL_Camera.mp4
    FP_Camera.mp4
    FR_Camera.mp4
    FW_Camera.mp4
    LF_Camera.mp4
    RT_Camera.mp4
    TP_Camera.mp4
  Meta/
    <sample_id>_meta_frame.csv
    <sample_id>_meta_time.csv
  PhysicalConfig/
  PipelinePlan/
  UploadManifests/
    <batch_signature>.json
  upload_registry.json
```

`Details.json` retains the original sample and camera field schema. Consumer file paths are relative to `0917-camera-fix`. As in `0826-part2`, `UploadManifests` contains one batch manifest. Per-sample internal rendering diagnostics are not part of this public release. Some existing provenance fields contain generation-time machine paths; use the relative `Details.json` paths to load the released data.

**Always use the new Video and Meta together. Do not pair camera-fix video with old `0826-part2` Meta.**

## Old-to-new sample mapping

The repository root contains one complete mapping file: `sample_id_mapping_0826_to_0917_fix.csv`. Its 6,560 rows and 19 columns preserve `old_sample_id == new_sample_id`; there are no unmatched samples. Treat IDs as strings to retain leading zeros. The mapping also identifies old/new paths, replay identity and the successful rendering round.

The `replacement_in_bos` mapping status describes selected source availability. It is not itself a publication or visual-quality label. Publication progress is stated above.

## Download and read

```bash
git clone --single-branch --branch 0917-camera-fix \
  https://www.modelscope.cn/datasets/GelerCAT/PhysicalWorld.git
```

The full release is large and uses Git LFS. To inspect metadata pointers without downloading the video payload first:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch 0917-camera-fix \
  https://www.modelscope.cn/datasets/GelerCAT/PhysicalWorld.git
```

After downloading the files you need:

```python
import json
from pathlib import Path

root = Path("PhysicalWorld/0917-camera-fix")
details = json.loads((root / "Details.json").read_text())
sample = next(s for s in details["samples"] if s["sample_id"] == "00000662")
first_person_video = root / sample["rgb_primary_file"]
frame_metadata = root / sample["frame_meta_file"]
time_metadata = root / sample["time_meta_file"]
```

## Previous releases and license

The existing `0826-part2`, `0520-lite`, and `master` branches are retained. This upload only changes the separate camera-fix branch. Refer to the original dataset card for project background and citation. The existing MIT License designation is preserved; raw third-party UE scene assets are not included.

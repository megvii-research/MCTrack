---
venue: IROS
year: 2025
repo: megvii-research__MCTrack
url: https://github.com/megvii-research/MCTrack
commit: a648ee2
paper: "MCTrack: A Unified 3D Multi-Object Tracking Framework for Autonomous Driving"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.py, docker/fetch_data.py
base_image: python:3.8-slim-bookworm
gpu_required: "no"
data: "downloaded: the authors' BaseVersion detections for KITTI (VirConv 51 MB; CasA 178 MB for the ablations) from their Google Drive; KITTI training labels bundled"
demo: "main.py on the 21 KITTI tracking training sequences (car), online and offline, evaluated with the bundled TrackEval copy and compared with the README table"
run_command: "docker build -t osrr/megvii-research__mctrack:demo . && mkdir -p data && chmod 777 data && docker run --rm --cpus=3 --memory=24g -v $PWD/data:/data osrr/megvii-research__mctrack:demo"
result: success
result_detail: "KITTI train, VirConv: online HOTA 82.65, MOTA 85.19, TP 22186, FP 1659, IDSW 22; offline HOTA 83.89, MOTA 86.56, TP 22150, FP 1311, IDSW 3: all ten numbers equal to the README, in three runs; paper Table 6 (offline) gives HOTA 83.90, MOTA 86.42. KITTI test, nuScenes val and Waymo not evaluated"
fixes: "lap 0.4.0 compiled, because the unpinned lap wheels (0.5.12 to 0.5.14) do not import with the pinned NumPy 1.22.0; SPLIT set to training in a temporary copy of the config, because the evaluator reads <detector>/training/data and main.py writes <detector>/val/data since pull request 37; bookworm base, because security packages of bullseye gave 404"
image_size: 1.21 GB
build_minutes: 6
work_minutes: 70
date: "2026-12-26"
---

## Summary

MCTrack is a rule-based 3D multi-object tracker: Kalman filters, a first matching on the ground plane with the Ro_GDIoU cost, and a second
matching on the image plane. It has no network and works on published detections. With the authors' prepared VirConv detections, the online and
the offline run on the KITTI training set give exactly the numbers of the README. The README command itself stops in the evaluation at the
current HEAD; a setting in the configuration avoids this.

## Repository

- HEAD a648ee2 (2026-03-24). No licence file (issue 29 asks for one, without an answer). One branch.
- `main.py`, `tracker/`, `kalmanfilter/`, `config/*.yaml`; `evaluation/static_evaluation/kitti` has a copy of TrackEval and the KITTI training labels
  (identical to the official `label_02` files, checked with `cmp`).
- Data: README section 3 links a Google Drive folder. Issue 23 says that the link is dead; on 2026-12-26 it worked.

## Steps

All containers ran with `--cpus=3 --memory=24g` and without GPU; the build used at most 3 jobs. The host was shared, so times are only indicative.

1. **Pass criterion, written before the first run.** Reference: the README rows "train". For each mode: HOTA and MOTA within 0.20, TP within 0.5 %,
   FP within 3 %, IDSW within 3. PASS only if both modes pass. It was not changed.
2. **Base image.** On `python:3.8-slim-bullseye`, `apt-get` got 404 for four packages of bullseye-security. The bookworm image works.
3. **`lap`.** `requirements.txt` pins NumPy 1.22.0 but not `lap`. The installed wheel (0.5.14) fails:
   ```
   File "main.py", line 15 ... tracker/matching.py, line 6: import lap
   ImportError: numpy.core.multiarray failed to import
   ```
   0.5.13 and 0.5.12 fail in the same way. The Dockerfile compiles 0.4.0, the next older release on PyPI (alternatives: "Test of this branch").
4. **README command, unchanged** (`python main.py --dataset kitti -e -p 3`). The tracking ends, then the evaluation stops:
   ```
   FileNotFoundError: 'results/kitti/<date>/virconv/training/data/0000.txt'
   ```
   `save_scene_results` (`utils/kitti_utils.py`) writes to `<detector>/<SPLIT>/data`, with `SPLIT: 'val'` in `config/kitti.yaml`. The evaluator
   reads `<detector>/<SPLIT_TO_EVAL>/data`, with `SPLIT_TO_EVAL` = `training` (`kitti_2d_box.py`). Before pull request 37 (merged on 2026-03-24)
   this path was the fixed word `val`, which agreed with the default configuration.
5. **Demo.** `docker/run_demo.py` copies the repository to a temporary folder, sets `SPLIT: training` there and links the authors' `val.json` as
   `training.json`. All parameters of the tracker stay as published, and no upstream file is changed.
6. **Ablations** and other checks, for information, without a criterion (below).

## Result

```
[demo] downloading /data/virconv/val.json
[demo] online                 HOTA 82.65  MOTA 85.19  TP 22186  FP 1659  FN 1884  IDSW 22  (106 s)
[demo]   online HOTA    README     82.65  here     82.65  diff    +0.00  limit   0.20  ok
[demo]   online MOTA    README     85.19  here     85.19  diff    -0.00  limit   0.20  ok
[demo]   online CLR_TP  README  22186.00  here  22186.00  diff    +0.00  limit 110.93  ok
[demo]   online CLR_FP  README   1659.00  here   1659.00  diff    +0.00  limit  49.77  ok
[demo]   online IDSW    README     22.00  here     22.00  diff    +0.00  limit   3.00  ok
[demo] offline                HOTA 83.89  MOTA 86.56  TP 22150  FP 1311  FN 1920  IDSW 3  (96 s)
[demo]   offline HOTA    README     83.89  here     83.89  diff    +0.00  limit   0.20  ok
[demo]   offline MOTA    README     86.56  here     86.56  diff    +0.00  limit   0.20  ok
[demo]   offline CLR_TP  README  22150.00  here  22150.00  diff    +0.00  limit 110.75  ok
[demo]   offline CLR_FP  README   1311.00  here   1311.00  diff    +0.00  limit  39.33  ok
[demo]   offline IDSW    README      3.00  here      3.00  diff    +0.00  limit   3.00  ok
[demo] RESULT: PASS
```

Three runs of both modes (one of them with a fresh download) gave the same numbers.

| KITTI train, VirConv | HOTA | MOTA | TP | FP | FN | IDSW |
| --- | --- | --- | --- | --- | --- | --- |
| Online, README | 82.65 | 85.19 | 22186 | 1659 | - | 22 |
| Online, here | 82.65 | 85.19 | 22186 | 1659 | 1884 | 22 |
| Offline, README | 83.89 | 86.56 | 22150 | 1311 | - | 3 |
| Offline, here | 83.89 | 86.56 | 22150 | 1311 | 1920 | 3 |
| Offline, paper Table 6 | 83.90 | 86.42 | - | 1261 | 1958 | 3 |

**Cost function (paper Table 6, offline).** The published code has no separate GIoU or DIoU cost for the ground plane. The weights w1 and w2 of
Ro_GDIoU were used instead: (1, 0) for GIoU and (0, 1) for DIoU, without a new tuning of the threshold. The paper reports the best result of each cost.

| Cost | Paper HOTA / MOTA / IDS | Here HOTA / MOTA / IDS | Here, online HOTA / MOTA / IDS |
| --- | --- | --- | --- |
| GIoU | 83.55 / 86.17 / 5 | 83.61 / 86.36 / 9 | 82.50 / 85.19 / 22 |
| DIoU | 83.69 / 86.37 / 3 | 82.96 / 85.44 / 12 | 81.89 / 85.13 / 32 |
| Ro_GDIoU | 83.90 / 86.42 / 3 | 83.89 / 86.56 / 3 | 82.65 / 85.19 / 22 |

Ro_GDIoU is the best in both modes, as in the paper. DIoU is lower than in the paper; the threshold that was not tuned again may be the reason (not checked).

**Second matching on the image plane (paper Table 7).** The paper does not name the mode; the runs here are online.

| Detector, matching | Paper MOTA / FN / FP / IDS | Here, published threshold 0.375 | Here, threshold 0.5 |
| --- | --- | --- | --- |
| VirConv, BEV | 85.9 / 2097 / 1279 / 24 | 85.19 / 1880 / 1664 / 22 | 85.91 / 2095 / 1277 / 19 |
| VirConv, BEV + RV | 85.9 / 2097 / 1276 / 24 | 85.19 / 1884 / 1659 / 22 | 85.83 / 2120 / 1273 / 18 |
| CasA, BEV | 83.9 / 1933 / 1902 / 30 | 80.86 / 1699 / 2886 / 21 | - |
| CasA, BEV + RV | 84.1 / 1937 / 1874 / 29 | 81.04 / 1702 / 2840 / 22 | - |

The published configuration is not the one of Table 7. With a score threshold of 0.5 (a value tried here, not given by the authors) the VirConv rows
are close. The effect of the second matching is as the paper says: nothing for VirConv, about +0.2 MOTA and fewer FP for CasA.

**Motion model** (`KALMAN_FILTER_POSE.MOTION_MODE`, HOTA / MOTA / IDSW): online CV 82.65 / 85.19 / 22, CA 82.54 / 85.19 / 24, CTRA 82.43 / 85.17 / 28;
offline CV 83.89 / 86.56 / 3, CA 83.56 / 86.19 / 6, CTRA 83.40 / 86.07 / 10. In issue 14 the authors also say that CV is slightly better than CA.

**nuScenes, information only.** On the two scenes of mini_val (81 frames), with the authors' CenterPoint file and `config/nuscenes.yaml` unchanged, the
nuScenes devkit gives AMOTA 0.834, MOTA 0.782, 8 identity switches. This is not comparable with AMOTA 0.740 on the 150 scenes of the val split.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/megvii-research__MCTrack.git
cd megvii-research__MCTrack
docker build -t osrr/megvii-research__mctrack:demo .
mkdir -p data && chmod 777 data
docker run --rm --cpus=3 --memory=24g -v "$PWD/data:/data" osrr/megvii-research__mctrack:demo
```

The run takes about 4 minutes and downloads 51 MB the first time. Add `python docker/run_demo.py --ablation` at the end for the cost, matching and
motion model runs (about 30 minutes, 178 MB more). `-v <folder>:/out -e OUTPUT_DIR=/out` keeps the tracks and the logs.

## Limitations / notes

- Not evaluated: KITTI test (the headline of the paper, HOTA 80.78 online and 82.56 offline) needs a submission to the KITTI server; nuScenes val needs
  metadata behind an account; Waymo needs a licence.
- The detections are the authors' files; VirConv and CasA were not run.
- The labels used in the evaluation are the training labels, and the parameters of the tracker were chosen by the authors on these sequences.
- `KF_YAW` observes the yaw of the velocity as yaw rate (`JH` is the identity; discussed in issue 17). The filtered yaw is not used in the KITTI output,
  which takes the yaw of the detection (`trajectory.py`, `global_xyz_lwh_yaw[2:]`), so it has no effect on these numbers.

## Test of this branch (2026-12-26)

CPU only, `--cpus=3 --memory=24g`, on copies of the repository inside the image.

**A small fix for the evaluation path.** In `get_default_dataset_config` of `kitti_2d_box.py`, `'SPLIT_TO_EVAL': 'training'` was replaced by
`'SPLIT_TO_EVAL': cfg["SPLIT"]`. The seqmap file for `val` exists in the repository, with the same 21 sequences as `training`. The tracks are the same files
with and without the change (equal checksums).

| `SPLIT`, command | HEAD (a648ee2) | With the change |
| --- | --- | --- |
| `val`, `-e` | stops: `File 0000.txt cannot be read` | HOTA 82.65, MOTA 85.19, 22186 / 1659 / 22 (TP / FP / IDSW) |
| `val`, `-e -m` | not run | HOTA 83.89, MOTA 86.56, 22150 / 1311 / 3 |
| `training`, `-e` (`val.json` linked as `training.json`) | works (the demo) | as `val`, `-e` |
| `test`, without `-e` (submission) | 29 track files | the same 29 files |
| `test`, `-e` | stops: `File 0000.txt cannot be read` | stops: `GT file not found: 0021.txt` (there are no public labels) |

The test split used the authors' `test.json` for VirConv (70 MB, same Google Drive folder). Its tracks were not submitted, so they have no score.

**`lap`.** With Python 3.8 and NumPy 1.22.0:

| Package | Import |
| --- | --- |
| Wheels of lap 0.5.12, 0.5.13, 0.5.14 | fails |
| lap 0.5.12 compiled by pip | fails |
| Wheels of lapx 0.5.5, 0.5.8, 0.5.9.post1, 0.5.11, 0.5.11.post1, 0.5.13, 0.9.4, 0.10.0 | fails |
| lap 0.4.0 compiled (needs `g++`, and NumPy installed before) | works |

The wheel of lap 0.5.14 also fails with NumPy 1.22.4, but works with 1.23.5 and 1.24.4. With NumPy 1.23.5 and lap 0.5.14 (and the change above) the README command gives
the same track files as the image, online and offline.

**Final test.** A fresh clone of this branch was built without cached layers, and the demo ran with a fresh download of the detections: the same numbers as in "Result",
`RESULT: PASS`, exit code 0.

## Reviewer note (2026-12-26)

The demo was run once more here from the kept image, and its tracks were scored with the official TrackEval (12c8791) instead of the copy in the
repository: online HOTA 82.65, MOTA 85.19, 22186 / 1659 / 1884 / 22; offline HOTA 83.89, MOTA 86.56, 22150 / 1311 / 1920 / 3 (TP / FP / FN / IDSW), all as above.
`success`: the published KITTI training rows are reproduced in full, against a criterion written before the first run. The test set of KITTI, nuScenes val and Waymo
stay unverified.

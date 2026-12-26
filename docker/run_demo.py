"""Run MCTrack on the 21 KITTI training sequences and compare with the README table.

The upstream main.py runs unchanged in a temporary copy of the repository. Only the
name of the split changes in the copied configuration: the tracker writes its result in
<detector>/<SPLIT>/data, while the evaluator reads <detector>/training/data, so SPLIT is
set to "training" and the detections (val.json) are linked as training.json.
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
import time

import yaml

from fetch_data import fetch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ("HOTA", "MOTA", "CLR_TP", "CLR_FP", "CLR_FN", "IDSW")

# README section 2, KITTI, set "train", detector VirConv.
README = {
    "online": {"HOTA": 82.65, "MOTA": 85.19, "CLR_TP": 22186, "CLR_FP": 1659, "IDSW": 22},
    "offline": {"HOTA": 83.89, "MOTA": 86.56, "CLR_TP": 22150, "CLR_FP": 1311, "IDSW": 3},
}


def limits(ref):
    """Largest accepted absolute difference for each metric."""
    return {
        "HOTA": 0.20,
        "MOTA": 0.20,
        "CLR_TP": 0.005 * ref["CLR_TP"],
        "CLR_FP": 0.03 * ref["CLR_FP"],
        "IDSW": 3,
    }


def run(name, data_dir, out_dir, mode="online", detector="virconv", change=None):
    """Run main.py with a changed copy of the configuration and return its metrics."""
    work = os.path.join(out_dir, name)
    shutil.copytree(REPO, work, ignore=shutil.ignore_patterns(".git", "data", "results"))
    detections = os.path.join(work, "data", "base_version", "kitti", detector)
    os.makedirs(detections)
    os.symlink(fetch(detector, data_dir), os.path.join(detections, "training.json"))

    suffix = "_offline" if mode == "offline" else ""
    path = os.path.join(work, "config", "kitti{}.yaml".format(suffix))
    with open(path, encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    cfg["SPLIT"] = "training"
    cfg["DETECTOR"] = detector
    if change is not None:
        change(cfg)
    with open(path, "w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream)

    command = [sys.executable, "main.py", "--dataset", "kitti", "-e", "-p", "3"]
    if mode == "offline":
        command.append("-m")
    start = time.time()
    with open(os.path.join(out_dir, name + ".log"), "w", encoding="utf-8") as log:
        status = subprocess.call(command, cwd=work, stdout=log, stderr=subprocess.STDOUT)
    if status != 0:
        with open(os.path.join(out_dir, name + ".log"), encoding="utf-8") as log:
            print(log.read()[-3000:])
        raise SystemExit("[demo] RESULT: FAIL (main.py ended with status {})".format(status))

    pattern = os.path.join(work, "results", "kitti", "*", detector, "training", "car_summary.txt")
    with open(glob.glob(pattern)[0], encoding="utf-8") as stream:
        names, values = stream.read().split("\n")[:2]
    table = dict(zip(names.split(), values.split()))
    result = {key: float(table[key]) for key in KEYS}
    print(
        "[demo] {:22s} HOTA {HOTA:.2f}  MOTA {MOTA:.2f}  TP {CLR_TP:.0f}  FP {CLR_FP:.0f}"
        "  FN {CLR_FN:.0f}  IDSW {IDSW:.0f}".format(name, **result)
        + "  ({:.0f} s)".format(time.time() - start)
    )
    return result


def check(mode, result):
    """Print the comparison with the README and return True when all metrics agree."""
    good = True
    for key, limit in limits(README[mode]).items():
        diff = result[key] - README[mode][key]
        inside = abs(diff) <= limit + 1e-9
        good = good and inside
        print(
            "[demo]   {} {:7s} README {:9.2f}  here {:9.2f}  diff {:+8.2f}  limit {:6.2f}  {}".format(
                mode, key, README[mode][key], result[key], diff, limit, "ok" if inside else "OUT"
            )
        )
    return good


def no_rv(cfg):
    cfg["IS_RV_MATCHING"] = False


def weights(w1, w2):
    def change(cfg):
        cfg["THRESHOLD"]["BEV"]["WEIGHT_RO_GDIOU"][0] = {"w1": w1, "w2": w2}

    return change


def motion(model):
    def change(cfg):
        cfg["KALMAN_FILTER_POSE"]["MOTION_MODE"][0] = model

    return change


def ablation(data_dir, out_dir):
    """Runs for paper Tables 6 and 7; printed for information, without a criterion."""
    for detector in ("virconv", "casa"):
        run(detector + "_bev", data_dir, out_dir, detector=detector, change=no_rv)
        run(detector + "_bev_rv", data_dir, out_dir, detector=detector)
    for mode in ("online", "offline"):
        run(mode + "_giou", data_dir, out_dir, mode, change=weights(1.0, 0.0))
        run(mode + "_diou", data_dir, out_dir, mode, change=weights(0.0, 1.0))
        run(mode + "_ca", data_dir, out_dir, mode, change=motion("CA"))
        run(mode + "_ctra", data_dir, out_dir, mode, change=motion("CTRA"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="also run the ablations")
    args = parser.parse_args()
    data_dir = os.environ.get("DATA_DIR", "/data")
    out_dir = os.environ.get("OUTPUT_DIR") or tempfile.mkdtemp(prefix="mctrack_")
    os.makedirs(out_dir, exist_ok=True)

    good = [check(mode, run(mode, data_dir, out_dir, mode)) for mode in ("online", "offline")]
    if args.ablation:
        ablation(data_dir, out_dir)
    print("[demo] RESULT: {}".format("PASS" if all(good) else "FAIL"))
    return 0 if all(good) else 1


if __name__ == "__main__":
    sys.exit(main())

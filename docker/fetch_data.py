"""Download the authors' KITTI BaseVersion detections (README section 3) and check them."""

import hashlib
import os
import shutil
import urllib.request

URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"
FILES = {
    "virconv": (
        "1PLWJdjo6H0k4GPGqWOv8jNJKTt1dt9YH",
        "19dd011a00c266dd3f5a4db58c43bf1f4171ae455cc682c34ee8e23b780f5a57",
    ),
    "casa": (
        "1lzJkd15Og1IbdcXz6p1QsV3kRHO_yTQR",
        "63d06ca1eef8ebb4a415471a52292d5521441927a50295110bdcb209e1cb2a23",
    ),
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(detector, data_dir):
    """Return the path of <data_dir>/<detector>/val.json, downloading it when missing."""
    file_id, expected = FILES[detector]
    path = os.path.join(data_dir, detector, "val.json")
    if not os.path.isfile(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print("[demo] downloading {}".format(path))
        with urllib.request.urlopen(URL.format(file_id), timeout=120) as reply:
            with open(path + ".part", "wb") as out:
                shutil.copyfileobj(reply, out)
        os.replace(path + ".part", path)
    if sha256(path) != expected:
        raise SystemExit("[demo] {}: unexpected checksum".format(path))
    return path

"""Site constants: where data lives and which tools to call."""
import os
import shutil
from pathlib import Path
# Prepended to every S3 path. Example usage:
#   n5 url          = pathjoin(N5_PREFIX, filename, N5_SUFFIX)
#   precomputed url = pathjoin(PRECOMPUTED_PREFIX, filename)
# Older scenes point at the retired bucket:
#   N5_PREFIX = "n5://https://d3mof5o.s3.amazonaws.com"
#   PRECOMPUTED_PREFIX = "precomputed://https://d3mof5o.s3.amazonaws.com"
N5_PREFIX = "n5://https://fast-s3.oit.duke.edu/freshscreen/dh-civm-public"
PRECOMPUTED_PREFIX = "precomputed://https://fast-s3.oit.duke.edu/freshscreen/dh-civm-public"

# Appended to every n5 path, to tell Neuroglancer where the data lives in the folder structure
N5_SUFFIX = "setup0/timepoint0/"

NEUROGLANCER_URL = "https://neuroglancer.freshscreen.com"

LIGHTSHEET_CONTRASTS = ["NeuN", "autof", "Thy1", "MBP", "ChAT"]

# rclone executable: $FRESHSCREEN_RCLONE, else rclone on the PATH, else the old Windows workstation install
RCLONE = os.environ.get("FRESHSCREEN_RCLONE") or shutil.which("rclone") or "K:/DevApps/rclone-v1.58.1-windows-amd64/rclone.exe"

# rclone remotes. Remote names come from each computer's rclone.conf, so they can be overridden per machine.
# DATA_REMOTE holds the n5/precomputed datasets and their _M4D.nhdr headers (same place N5_PREFIX points at).
# JSON_REMOTE is where the freshscreen display jsons are published.
DATA_REMOTE = os.environ.get("FRESHSCREEN_DATA_REMOTE", "ceph:freshscreen/dh-civm-public")
JSON_REMOTE = os.environ.get("FRESHSCREEN_JSON_REMOTE", "d3mof5o:d3mof5o")

# Local copies of small n5 pyramid levels, used to compute display ranges. Safe to delete at any time.
# $FRESHSCREEN_CACHE, else the large B: data drive on Windows (Citrix's C: drive is small), else the home folder
WINDOWS_CACHE_DIR = Path("B:/Freshscreen_Library/cache")


def _default_cache_dir() -> Path:
    if os.environ.get("FRESHSCREEN_CACHE"):
        return Path(os.environ["FRESHSCREEN_CACHE"])
    if os.name == "nt" and Path(WINDOWS_CACHE_DIR.anchor).is_dir():
        return WINDOWS_CACHE_DIR
    return Path.home() / ".cache" / "freshscreen"


CACHE_DIR = _default_cache_dir()

# resolve converts relative path to abspath and resolves any links
REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
TEMP_DIR = DATA_DIR / "temp"
SEGMENT_COLORS_DIR = DATA_DIR / "segment_colors"

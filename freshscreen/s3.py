"""Read dataset metadata from the Freshscreen S3 bucket with rclone, instead of a local freshscreen library.

Only two things are ever read:
  - the dataset's _M4D.nhdr header (small text, read straight into memory)
  - one small n5 pyramid level, copied into CACHE_DIR, to compute the display range

Everything else in a scene is just the dataset's url.
"""
from __future__ import annotations

import io
import logging
import shutil
import subprocess
from pathlib import Path

import nrrd
import zarr

from .config import CACHE_DIR, DATA_REMOTE, N5_SUFFIX, RCLONE
from .display_range import DEFAULT_MAX_VOXELS, _pick_array


def rclone(*args, stdin: str | None = None) -> str:
    """runs rclone with the given arguments and returns its stdout. raises CalledProcessError if rclone fails"""
    cmd = [RCLONE, *[str(a) for a in args]]
    logging.debug("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, input=stdin, capture_output=True, text=True)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(result.returncode, cmd, result.stdout, result.stderr)
    return result.stdout


def remote_path(name: str) -> str:
    """full rclone path of a file or folder in the dataset bucket"""
    return "{}/{}".format(DATA_REMOTE, name)


def nhdr_name(dataset_name: str) -> str:
    """the header uploaded next to a dataset: 15mo-WT-M_N02_dwi.n5 -> 15mo-WT-M_N02_dwi_M4D.nhdr"""
    stem = dataset_name.rstrip("/").rsplit(".", 1)[0]
    return "{}_M4D.nhdr".format(stem)


def read_text(name: str) -> str:
    """returns the contents of one file in the dataset bucket. raises FileNotFoundError if it is missing or empty

    The file is named with --files-from and --no-traverse. A plain `rclone cat remote/file` lists the
    whole parent folder first, which is every dataset on freshscreen and takes several seconds."""
    text = rclone("cat", DATA_REMOTE, "--files-from", "-", "--no-traverse", stdin=name + "\n")
    if not text.strip():
        raise FileNotFoundError("not found on S3: {}".format(remote_path(name)))
    return text


def read_nhdr_header(dataset_name: str) -> dict:
    """reads the _M4D.nhdr header of an n5 or precomputed dataset from S3, without downloading any image data"""
    return nrrd.read_header(io.StringIO(read_text(nhdr_name(dataset_name))))


def cache_n5_level(n5_name: str, max_voxels: int = DEFAULT_MAX_VOXELS) -> Path:
    """copies just enough of an n5 from S3 for compute_display_range, and returns the local n5 path

    First copies the attributes.json of each folder down to the pyramid levels (a few KB), which is
    all zarr needs to see every level's size. Then picks the level the same way compute_display_range
    does and copies only that level's chunks. Once a level is cached, rclone is not called again
    (delete the folder, or call clear_cache, to fetch a re-uploaded dataset).

    The attributes files are named explicitly (--files-from) rather than found with an --include
    filter, because a filter makes rclone list every chunk folder of s0, which takes minutes on
    supersampled volumes like tdi5um-color."""
    n5_name = n5_name.rstrip("/")
    local = CACHE_DIR / n5_name
    remote = remote_path(n5_name)
    # written only after the level copied successfully, so an interrupted copy is retried next time
    done_marker = local / "cached_level.txt"
    if done_marker.exists():
        return local
    pyramid = N5_SUFFIX.strip("/")  # setup0/timepoint0

    # one non-recursive listing finds the level folders (s0, s1, ...)
    try:
        levels = [d.strip("/") for d in rclone("lsf", "--dirs-only", "{}/{}".format(remote, pyramid)).split()]
    except subprocess.CalledProcessError as e:
        raise FileNotFoundError("n5 not found on S3: {}\n{}".format(remote, e.stderr)) from e
    if not levels:
        raise FileNotFoundError("no pyramid levels found on S3 under {}/{}".format(remote, pyramid))

    attribute_files = ["attributes.json", "setup0/attributes.json", "{}/attributes.json".format(pyramid)]
    attribute_files += ["{}/{}/attributes.json".format(pyramid, level) for level in levels]
    rclone("copy", remote, local, "--files-from", "-", "--no-traverse", stdin="\n".join(attribute_files) + "\n")

    level = _pick_array(zarr.open(zarr.N5Store(str(local)), mode="r")[N5_SUFFIX], max_voxels)
    logging.info("caching %s level %s %s", n5_name, level.path, level.shape)
    rclone("copy", "{}/{}".format(remote, level.path), local / level.path)
    done_marker.write_text(level.path + "\n")
    return local


def clear_cache():
    """deletes every cached n5 level"""
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)

# -*- coding: utf-8 -*-
"""
Unicode-path shim for ConverseNet's main_test_converse_dncnn.py

Why: OpenCV's cv2.imread / cv2.imwrite on Windows use the ANSI API and fail on
non-ASCII paths (this project root contains Chinese characters), so cv2.imread
returns None and cv2.imwrite silently writes nothing.

What: this wrapper monkeypatches cv2.imread / cv2.imwrite with byte-stream
equivalents (np.fromfile + cv2.imdecode / cv2.imencode + ndarray.tofile),
then runs the original script's main() unchanged with the same CLI args.

The repository is NOT modified. Everything stays inside the project directory.

Usage (from repo/ConverseNet, or anywhere - the wrapper chdirs itself):
    conda run -n converse2d --no-capture-output python <this file> \
        --testset_name set12 --noise_level_img 25 \
        --testsets <path> --results <path>
"""
import os
import sys

import numpy as np
import cv2

_orig_imread = cv2.imread
_orig_imwrite = cv2.imwrite


def _imread(filename, flags=cv2.IMREAD_COLOR):
    try:
        path = os.fspath(filename)
    except TypeError:
        return _orig_imread(filename, flags)
    if path.isascii():
        return _orig_imread(path, flags)
    try:
        buf = np.fromfile(path, dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def _imwrite(filename, img, params=None):
    try:
        path = os.fspath(filename)
    except TypeError:
        return _orig_imwrite(filename, img, params)
    if path.isascii():
        return _orig_imwrite(path, img, params)
    ext = os.path.splitext(path)[1]
    if not ext:
        return False
    try:
        ok, buf = cv2.imencode(ext, img, params if params is not None else [])
    except cv2.error:
        return False
    if not ok:
        return False
    try:
        buf.tofile(path)
    except (OSError, ValueError):
        return False
    return True


cv2.imread = _imread
cv2.imwrite = _imwrite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(ROOT, "repo", "ConverseNet")

if not os.path.isdir(REPO):
    sys.exit("repo not found: {}".format(REPO))

sys.path.insert(0, REPO)
os.chdir(REPO)

sys.argv = [os.path.join(REPO, "main_test_converse_dncnn.py")] + sys.argv[1:]

import main_test_converse_dncnn  # noqa: E402

if __name__ == "__main__":
    main_test_converse_dncnn.main()

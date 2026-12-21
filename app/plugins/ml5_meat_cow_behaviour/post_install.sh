#!/bin/sh
# detectron2 has no PyPI wheel: built from source once torch (requirements.txt) is installed.
# Pinned to the commit the platform has served ml5 with (the AI team gave no version).
set -e
pip install --no-cache-dir --no-build-isolation \
  'git+https://github.com/facebookresearch/detectron2.git@a2f4a8771ab77e8411c26b27f24f9489a28a2453'

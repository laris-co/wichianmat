#!/bin/bash
# age.sh <age> [pose]: grow one kitten -> kit-<age>.npz (needs pyamg, a fast solver for large networks)
cd "$(dirname "$0")"; exec uv run --no-project --with numpy --with scipy --with scikit-image --with pillow --with pyamg python age.py "$@"

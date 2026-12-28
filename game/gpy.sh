#!/bin/bash
# python with what the game cat needs
exec uv run --no-project --with numpy --with scipy --with scikit-image --with pillow --with fast-simplification python "$@"

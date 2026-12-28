#!/bin/bash
# python with the four libraries the cat needs; uv fetches them on the first run
exec uv run --no-project --with numpy --with scipy --with scikit-image --with pillow python "$@"

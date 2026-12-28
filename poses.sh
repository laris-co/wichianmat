#!/bin/bash
# which bone moves which skin, then the three resting poses -> sit.npz lie.npz curl.npz
cd "$(dirname "$0")"; set -e; ./py.sh weights.py; for p in ${*:-sit lie curl}; do ./py.sh pose.py $p; done

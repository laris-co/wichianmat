#!/bin/bash
# from the measured skeleton to a cat with fur: skin, coat, scene -> siamese.blend.   ./build.sh coat = keep the skin, grow the coat again
cd "$(dirname "$0")"; set -eo pipefail
[ "$1" = coat ] || ./py.sh body.py
./py.sh coat.py
./blender.sh --factory-startup --python-exit-code 1 --python scene.py -- "$PWD/siamese.blend" 2>&1 | grep -E 'SAVED|Error|line '

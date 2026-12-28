#!/bin/bash
# walk.sh [folder] [samples] [percent]: the film of her walk from the front quarter -> <folder>/walk.mp4 and walk.jpg (needs ffmpeg)
# she walks three strides, turns her head, looks at you, turns back, and it goes round. 104 pictures, 23 s each on a Mac mini M6; ./walk.sh final 8 40 is a quick look
cd "$(dirname "$0")"; set -eo pipefail; mkdir -p "${1:-final}/walk"; O=$(cd "${1:-final}" && pwd)
./blender-one.sh siamese.blend --python-exit-code 1 --python walk_render.py -- "$O/walk" "${2:-40}" "${3:-100}" quarter coat 0 104 1 look 2>&1 | grep --line-buffered -E 'FRAME|Error|line '
./py.sh walk_loop.py "$O"

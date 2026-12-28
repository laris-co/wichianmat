#!/bin/bash
# the light cat for games: fewer triangles, unwrap, painted coat, bones and clips -> game/siamese.glb
cd "$(dirname "$0")/.."; set -e
game/gpy.sh game/g1_mesh.py
./blender.sh --factory-startup --python-exit-code 1 --python game/g2_uv.py > /dev/null
game/gpy.sh game/g3_paint.py
game/gpy.sh game/g4_glb.py game/siamese.glb

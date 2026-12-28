#!/bin/bash
# everything the two viewer pages load: the cat and her poses, the skeleton, the muscles, and what lies inside each resting pose -> viewer/
cd "$(dirname "$0")"; set -e
./py.sh cat_pack.py
./py.sh skel.py; ./py.sh bonepose_pack.py
./py.sh flesh_pack.py; for p in sit lie sleep; do ./py.sh fleshpose_pack.py $p; done

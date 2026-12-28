#!/bin/bash
# heroes.sh <folder> [percent] [samples] [which...]: the portrait for the top of the page, wide and tall, and the square one -> <folder>/hero-{wide,tall,square}.png
cd "$(dirname "$0")"; O=${1:?folder}; PC=${2:-100}; SA=${3:-96}; shift 3; mkdir -p "$O"
h(){ env KEEP=.5 STOP=4 ROOM=dusk NODES='Eye.PupilW=.30,Eye.PupilH=.36' NOD=${NOD:-9} TILT=${TILT:-5} EARL=8 OFF=12 HIGH=${HIGH:--.05} "$@" 2>&1 | grep -E 'HERO|Error|line '; }
B="./blender-one.sh siamese.blend --python-exit-code 1 --python hero.py --"; Y=${YAW:-31}
for w in ${*:-wide tall square}; do case $w in
wide) h LENS=150 DOWN=-.12 SIDE=-.52 RES=2080x1170 $B $O/hero-wide.png $SA $PC $Y;;
tall) h LENS=185 DOWN=.30 SIDE=0 RES=1040x1820 $B $O/hero-tall.png $SA $PC $Y;;
square) h LENS=276 DOWN=-.12 SIDE=.12 RES=2000x2000 $B $O/hero-square.png $SA $PC $Y;;
esac; done

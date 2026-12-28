#!/bin/bash
# blender-one.sh: Blender without a window, one at a time, first come first served: two renders at once are slower than one after the other
# BLENDER_BIN is only for testing.
Q=/tmp/blender-one.queue; L=/tmp/blender-one.lock; mkdir -p "$Q"
T="$Q/$(perl -MTime::HiRes=time -e 'printf "%.6f",time').$$"; : > "$T"; got=
trap 'rm "$T" 2>/dev/null; [ -n "$got" ] && { rm "$L/pid"; rmdir "$L"; }' EXIT; trap 'exit 143' TERM INT
while :; do
  first=; for t in "$Q"/*; do p=${t##*.}; if kill -0 "$p" 2>/dev/null; then first=$t; break; else rm "$t" 2>/dev/null; fi; done
  if [ "$first" = "$T" ]; then
    if mkdir "$L" 2>/dev/null; then got=1; echo $$ > "$L/pid"; rm "$T"; break; fi
    p=$(cat "$L/pid" 2>/dev/null); if [ -n "$p" ] && ! kill -0 "$p" 2>/dev/null; then rm "$L/pid"; rmdir "$L"; continue; fi
  fi
  sleep 1
done
nice -n 10 "${BLENDER_BIN:-/Applications/Blender.app/Contents/MacOS/Blender}" --background "$@"

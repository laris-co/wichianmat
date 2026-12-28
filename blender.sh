#!/bin/bash
# Blender without a window. BLENDER=/path/to/blender if yours lives somewhere else
exec "${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}" --background "$@"

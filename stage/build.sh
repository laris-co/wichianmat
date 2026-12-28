#!/bin/bash
# build.sh [out]: the engine, Rust to WebAssembly, no crates -> stage.wasm
set -e; cd "$(dirname "$0")"; O=${1:-stage.wasm}
rustc --edition 2021 --crate-type cdylib --crate-name stage --target wasm32-unknown-unknown -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols -o "$O" src/lib.rs
ls -la "$O" | awk '{print $5, "bytes", $9}'

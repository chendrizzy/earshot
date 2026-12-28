#!/bin/sh
# Fetch the official Steinberg VST3 SDK for earshot-render's VST3 host (spec v0.4 phase 6b, VST3 host support).
# The SDK stays OUT of the repo tree: default ~/.cache/earshot/vst3sdk, or $EARSHOT_VST3_SDK (Package.swift and
# capture/vst3-canaries/build.sh read the same variable). Only the pluginterfaces submodule is fetched: the host
# and the canaries use interfaces only (no SDK library is built).
#
# Pinned and verified 2026-11-30:
#   steinbergmedia/vst3sdk           tag v3.8.0_build_66  commit 9fad9770f2ae8542ab1a548a68c1ad1ac690abe0
#   steinbergmedia/vst3_pluginterfaces (submodule)        commit 31d6eeba6daaa3e2a8bfbe3e7a90ca0b7fbfbc1c
# Licence: MIT (LICENSE.txt of both repositories at those commits, "Copyright (c) 2025, Steinberg Media Technologies
# GmbH"; MIT since SDK 3.8.0, earlier releases were GPLv3 or the proprietary Steinberg licence). The script refuses
# a checkout whose licence is not MIT. Not legal advice.
set -eu
TAG=v3.8.0_build_66
SDK_SHA=9fad9770f2ae8542ab1a548a68c1ad1ac690abe0
PI_SHA=31d6eeba6daaa3e2a8bfbe3e7a90ca0b7fbfbc1c
dir=${EARSHOT_VST3_SDK:-$HOME/.cache/earshot/vst3sdk}
if [ ! -d "$dir/.git" ]; then
    mkdir -p "$(dirname "$dir")"
    git clone -q --depth 1 --branch "$TAG" https://github.com/steinbergmedia/vst3sdk.git "$dir"
fi
git -C "$dir" submodule update -q --init --depth 1 pluginterfaces
got=$(git -C "$dir" rev-parse HEAD)
gotpi=$(git -C "$dir/pluginterfaces" rev-parse HEAD)
[ "$got" = "$SDK_SHA" ] || { echo "vst3sdk at $got, expected $SDK_SHA ($TAG)" >&2; exit 1; }
[ "$gotpi" = "$PI_SHA" ] || { echo "pluginterfaces at $gotpi, expected $PI_SHA" >&2; exit 1; }
for f in "$dir/LICENSE.txt" "$dir/pluginterfaces/LICENSE.txt"; do
    grep -q "^MIT License" "$f" || { echo "$f is not the MIT licence: stop" >&2; exit 1; }
done
echo "$dir"

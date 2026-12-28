#!/bin/sh
# Build the earshot VST3 canaries into capture/.build/vst3-canaries/earshot-canaries.vst3 (a build dir, loaded by
# path; never installed). Needs the pinned SDK interfaces (capture/vst3/fetch-sdk.sh). Prints the bundle path.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
sdk=$("$here/../vst3/fetch-sdk.sh")
out="$here/../.build/vst3-canaries/earshot-canaries.vst3"
mkdir -p "$out/Contents/MacOS"
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -Wno-unused-parameter -bundle -I "$sdk" -framework CoreFoundation \
    -o "$out/Contents/MacOS/earshot-canaries" "$here/canaries.cpp"
cat > "$out/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>earshot-canaries</string>
<key>CFBundleIdentifier</key><string>earshot.canaries.vst3</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleVersion</key><string>0.4.0</string>
</dict></plist>
PLIST
echo "$out"

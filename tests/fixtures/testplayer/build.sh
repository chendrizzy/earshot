#!/bin/bash
# Builds the earshot test player .app into <out dir> (a scratch dir; never commit the binary).
#   build.sh <out dir> [bundle id]   -> <out dir>/TestPlayer.app
# No codesign step: swiftc's linker ad-hoc signature is enough for a local fixture.
set -euo pipefail
out=${1:?usage: build.sh <out dir> [bundle id]}
bid=${2:-com.soundboard.earshot-testplayer}
here=$(cd "$(dirname "$0")" && pwd)
app="$out/TestPlayer.app"
mkdir -p "$app/Contents/MacOS"
swiftc -O -swift-version 5 -o "$app/Contents/MacOS/TestPlayer" "$here/main.swift"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>$bid</string>
<key>CFBundleName</key><string>earshot test player</string>
<key>CFBundleExecutable</key><string>TestPlayer</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>LSUIElement</key><true/>
</dict></plist>
PLIST
echo "$app"

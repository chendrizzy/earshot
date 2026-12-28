#!/bin/sh
# Build the earshot CLAP canaries into capture/.build/clap-canaries/earshot-canaries.clap (a build dir, loaded by
# path; never installed). Prints the bundle path.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../.build/clap-canaries/earshot-canaries.clap"
mkdir -p "$out/Contents/MacOS"
clang -std=c11 -O2 -Wall -Wextra -Werror -bundle -I "$here/../Vendor/clap/include" \
    -o "$out/Contents/MacOS/earshot-canaries" "$here/canaries.c"
cat > "$out/Contents/Info.plist" <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>earshot-canaries</string>
<key>CFBundleIdentifier</key><string>earshot.canaries.clap</string>
<key>CFBundlePackageType</key><string>BNDL</string>
<key>CFBundleVersion</key><string>0.4.0</string>
</dict></plist>
EOF
echo "$out"

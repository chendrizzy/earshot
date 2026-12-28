#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
version="${1:-}"
mode="${2:-}"
identity="${EARSHOT_SIGN_IDENTITY:-}"
profile="${EARSHOT_NOTARY_PROFILE:-}"
out_dir="${EARSHOT_RELEASE_OUT:-$root/dist}"

if [[ ! "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || [[ -n "$mode" && "$mode" != "--prepare-only" ]]; then
    printf 'Usage: %s VERSION [--prepare-only]\n' "$0" >&2
    exit 2
fi

if [[ "$mode" != "--prepare-only" && -z "$profile" ]]; then
    printf 'Set EARSHOT_NOTARY_PROFILE to a notarytool keychain profile, or use --prepare-only.\n' >&2
    exit 2
fi

if [[ -z "$identity" ]]; then
    identities="$(security find-identity -v -p codesigning 2>/dev/null | awk -F '"' '/Developer ID Application:/{print $2}')"
    count="$(printf '%s\n' "$identities" | awk 'NF{n++} END{print n+0}')"
    if [[ "$count" -ne 1 ]]; then
        printf 'Set EARSHOT_SIGN_IDENTITY; found %s Developer ID Application identities.\n' "$count" >&2
        exit 2
    fi
    identity="$(printf '%s\n' "$identities" | awk 'NF{print; exit}')"
fi

capture_helper="$root/capture/.build/release/earshot-capture"
render_helper="$root/capture/.build/release/earshot-render"
archive="$out_dir/earshot-$version-macos-arm64.zip"

if [[ -e "$archive" ]]; then
    printf 'Refusing to overwrite existing archive: %s\n' "$archive" >&2
    exit 2
fi

mkdir -p "$out_dir"
(cd "$root/capture" && swift build -c release)

codesign --force --timestamp --options runtime --sign "$identity" "$capture_helper"
codesign --force --timestamp --options runtime --entitlements "$root/capture/earshot-render.entitlements" --sign "$identity" "$render_helper"
codesign --verify --strict "$capture_helper"
codesign --verify --strict "$render_helper"

stage="$(mktemp -d "${TMPDIR:-/tmp}/earshot-release.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
bundle="$stage/earshot-$version-macos-arm64"
mkdir -p "$bundle"
cp "$capture_helper" "$render_helper" "$root/LICENSE" "$bundle/"
cat > "$bundle/INSTALL.txt" <<'EOF'
Earshot helper install

Copy earshot-capture and earshot-render to ~/.local/bin. Keep this folder on PATH.
The Earshot Python package finds each helper on PATH when its repository build folder is absent.
This archive is an Apple Silicon macOS build. Check the Earshot README for macOS limits.
EOF

ditto -c -k --sequesterRsrc --keepParent "$bundle" "$archive"
shasum -a 256 "$archive"

if [[ "$mode" == "--prepare-only" ]]; then
    printf 'Prepared and signed. This archive is not notarized and is not a public release.\n'
    exit 0
fi

xcrun notarytool submit "$archive" --keychain-profile "$profile" --wait
printf 'Notarization finished. ZIP archives cannot be stapled; Gatekeeper may need network access to check the ticket.\n'

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_SRC_DIR="$ROOT_DIR/app"
DAEMON_DIR="$ROOT_DIR/daemon"
DIST_DIR="$ROOT_DIR/dist"
APP_BUNDLE="$DIST_DIR/MLXDictate.app"

echo "==> Building MLXDictate (release)..."
swift build --package-path "$APP_SRC_DIR" -c release

BIN_DIR="$(swift build --package-path "$APP_SRC_DIR" -c release --show-bin-path)"
BIN_PATH="$BIN_DIR/MLXDictate"

if [[ ! -x "$BIN_PATH" ]]; then
  echo "ERROR: Built binary not found at $BIN_PATH" >&2
  exit 1
fi

echo "==> Assembling $APP_BUNDLE..."
rm -rf "$APP_BUNDLE"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cp "$BIN_PATH" "$APP_BUNDLE/Contents/MacOS/MLXDictate"
cp "$APP_SRC_DIR/Info.plist" "$APP_BUNDLE/Contents/Info.plist"
printf '%s\n' "$DAEMON_DIR" > "$APP_BUNDLE/Contents/Resources/daemon-path.txt"

CODESIGN_IDENTITY="${MLX_DICTATE_CODESIGN_IDENTITY:--}"
if [[ "$CODESIGN_IDENTITY" == "-" ]]; then
  echo "==> Ad-hoc code signing $APP_BUNDLE (set MLX_DICTATE_CODESIGN_IDENTITY for persistent permissions)..."
else
  echo "==> Code signing $APP_BUNDLE with identity '$CODESIGN_IDENTITY'..."
fi
codesign --force --deep --sign "$CODESIGN_IDENTITY" "$APP_BUNDLE"
codesign --verify --deep --strict "$APP_BUNDLE"

echo "==> Done: $APP_BUNDLE"

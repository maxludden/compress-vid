#!/bin/bash
# Build the Swift notification panel and assemble it as a menu-bar-less .app bundle.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
app_dir="${1:-$HOME/Library/Application Support/compress-vid-auto}"
bundle="$app_dir/CompressVidNotifier.app"

(cd "$here/notifier" && swift build -c release)
bin="$(cd "$here/notifier" && swift build -c release --show-bin-path)/CompressVidNotifier"

rm -rf "$bundle"
mkdir -p "$bundle/Contents/MacOS"
cp "$bin" "$bundle/Contents/MacOS/CompressVidNotifier"
cat > "$bundle/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>com.maxludden.compress-vid-notifier</string>
  <key>CFBundleName</key><string>CompressVidNotifier</string>
  <key>CFBundleExecutable</key><string>CompressVidNotifier</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSUIElement</key><true/>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
codesign --force --sign - "$bundle"
echo "built $bundle"

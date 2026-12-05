#!/bin/bash
# Install (or reinstall) the idle-triggered compression LaunchAgent.
#   ./install.sh            install and start checking every minute
#   ./install.sh uninstall  remove the agent (state and logs are kept)
set -euo pipefail
label="com.maxludden.saoa-compress"
plist="$HOME/Library/LaunchAgents/$label.plist"
app_dir="$HOME/Library/Application Support/compress-vid-auto"
project="$(cd "$(dirname "$0")/.." && pwd)"
domain="gui/$(id -u)"

marker="$app_dir/reinstall_prompt_pending"

launchctl bootout "$domain/$label" 2>/dev/null || true
if [[ "${1:-}" == "uninstall" ]]; then
    rm -f "$plist"
    # The next manual `compress-vid` run offers (once) to reinstall.
    mkdir -p "$app_dir" && touch "$marker"
    echo "removed $label"; exit 0
fi
rm -f "$marker"

(cd "$project" && uv sync -q)
"$project/automation/build-notifier.sh" "$app_dir" >/dev/null
mkdir -p "$app_dir/logs"
# Start the 30-minute clock now so installing never begins an encode immediately.
[[ -f "$app_dir/last_start" ]] || date +%s > "$app_dir/last_start"

cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array>
    <string>$project/.venv/bin/compress-vid-auto</string>
    <string>tick</string>
  </array>
  <key>StartInterval</key><integer>60</integer>
  <key>Nice</key><integer>10</integer>
  <key>AbandonProcessGroup</key><true/>
  <key>LimitLoadToSessionType</key><string>Aqua</string>
  <key>EnvironmentVariables</key><dict>
    <key>PATH</key><string>/opt/homebrew/opt/ffmpeg-full/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
    <key>HOME</key><string>$HOME</string>
  </dict>
  <key>StandardOutPath</key><string>$app_dir/logs/launchd.out.log</string>
  <key>StandardErrorPath</key><string>$app_dir/logs/launchd.err.log</string>
</dict></plist>
PLIST

launchctl bootstrap "$domain" "$plist"
echo "installed $label (checks every 60 s; logs in $app_dir/logs)"

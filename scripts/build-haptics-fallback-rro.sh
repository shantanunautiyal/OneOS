#!/bin/sh
# OneOSHapticsFallback.apk (switcher/overlays/haptics_fallback): config_hapticsFallbackToOnOffDirectly=true,
# a static overlay for the guest framework. The Tab A9's Samsung vibrator HAL reports no supported effects
# on One UI either, and AOSP's VibratorManagerService drops every predefined effect (keyboard ticks, touch
# feedback) unless this bool is on, which is how One UI's own vibrator service plays them: a plain timed on/off.
# The bool's resource ID is the image's, so the overlay is linked against that image's framework-res.apk and
# guest_prepare.sh installs it only when the guest's framework-res.apk has the sha256 printed below.
# Usage: scripts/build-haptics-fallback-rro.sh <guest framework-res.apk> <out.apk>
set -e
R=$(cd "$(dirname "$0")/.." && pwd); FWR=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
mkdir -p "$(dirname "$2")" && OUT=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
SDK=${ANDROID_HOME:-/opt/android-sdk}; BT=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
RRO=$R/switcher/overlays/haptics_fallback; W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
"$BT/aapt2" compile --dir "$RRO/res" -o "$W/res.zip"
"$BT/aapt2" link -o "$W/u.apk" -I "$FWR" --manifest "$RRO/AndroidManifest.xml" --min-sdk-version 31 --target-sdk-version 36 --no-resource-deduping "$W/res.zip"
"$BT/zipalign" -p -f 4 "$W/u.apk" "$W/a.apk"
"$BT/apksigner" sign --ks "${KEYSTORE:-$HOME/.android/debug.keystore}" --ks-pass pass:android --ks-key-alias androiddebugkey --key-pass pass:android --out "$OUT" "$W/a.apk"
rm -f "$OUT.idsig"
echo "built $OUT for framework-res.apk sha256 $(shasum -a 256 "$FWR" | cut -d' ' -f1)"

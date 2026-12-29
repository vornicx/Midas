#!/bin/sh
# Builds Midas.dmg. Usage: build.sh VERSION OUTPUT_FOLDER   (on a Mac)
set -eu
version=$1
out=$2
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
python3 "$here/../parts.py" macos "$work/parts"

app="$work/disk/Install Midas.app"
inside="$app/Contents"
mkdir -p "$work/disk" "$out"
osacompile -o "$app" "$here/midas.applescript"
lipo -create "$work/parts/uv-arm64" "$work/parts/uv-x86_64" -output "$inside/Resources/uv"
chmod 755 "$inside/Resources/uv"
cp "$here/install.sh" "$inside/Resources/install.sh"
cp "$work/parts/midas.icns" "$inside/Resources/applet.icns"
[ ! -f "$inside/Resources/Assets.car" ] || mv "$inside/Resources/Assets.car" "$work/"  # it would win over our icon
plutil -remove CFBundleIconName "$inside/Info.plist" 2>/dev/null || true
plutil -replace CFBundleIdentifier -string io.github.vornicx.midas.installer "$inside/Info.plist"
plutil -replace CFBundleShortVersionString -string "$version" "$inside/Info.plist"
# No developer account: this signature only says that the app is whole.
codesign --force --sign - "$inside/Resources/uv"
codesign --force --deep --sign - "$app"
codesign --verify --deep --strict "$app"
hdiutil create -size 200m -volname Midas -srcfolder "$work/disk" -format UDZO -ov "$out/Midas.dmg"

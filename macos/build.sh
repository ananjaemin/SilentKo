#!/bin/sh
# Build SilentKo.app next to the Python files. It runs from this folder only.
set -eu
cd "$(dirname "$0")/.."
libdir=$(.venv/bin/python -c 'import sysconfig;print(sysconfig.get_config_var("LIBDIR"))')
mkdir -p SilentKo.app/Contents/MacOS
cp macos/Info.plist SilentKo.app/Contents/Info.plist
xcrun clang -isysroot "$(xcrun --sdk macosx --show-sdk-path)" -O2 -framework Foundation \
  -L"$libdir" -Wl,-rpath,"$libdir" -lpython3.12 macos/launcher.m -o SilentKo.app/Contents/MacOS/SilentKo
codesign --force --sign - SilentKo.app
codesign --verify --strict SilentKo.app

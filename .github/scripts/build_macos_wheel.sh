#!/usr/bin/env bash
# Build a universal2 (arm64 + x86_64) precompiled Metal wheel on macOS.
set -euo pipefail

if [ "$(uname -s)" != "Darwin" ]; then
  echo "build_macos_wheel.sh must run on macOS" >&2
  exit 1
fi

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-11.0}"
SOURCE_DIR="src/uniraster/_csrc"

mkdir -p src/uniraster/_bin
clang++ -std=c++17 -O3 -fobjc-arc -fPIC -shared -DUNIRASTER_EXPORTS=1 \
  -arch arm64 -arch x86_64 -mmacosx-version-min="${MACOSX_DEPLOYMENT_TARGET}" \
  "${SOURCE_DIR}/splitspace_metal.mm" \
  -framework Foundation -framework Metal \
  -o src/uniraster/_bin/libuniraster_metal.dylib

lipo -info src/uniraster/_bin/libuniraster_metal.dylib
otool -L src/uniraster/_bin/libuniraster_metal.dylib

rm -rf dist_raw
uv build --wheel --out-dir dist_raw
uvx --from wheel wheel tags --remove \
  --platform-tag "macosx_${MACOSX_DEPLOYMENT_TARGET//./_}_universal2" \
  dist_raw/*.whl
uvx --from delocate delocate-wheel \
  --require-archs "arm64 x86_64" \
  --require-target-macos-version "${MACOSX_DEPLOYMENT_TARGET}" \
  -w dist dist_raw/*.whl

wheel="$(ls dist/*.whl)"
case "$(basename "$wheel")" in
  uniraster-*-py3-none-macosx_*_universal2.whl) ;;
  *) echo "Expected a macosx universal2 wheel, got: $wheel" >&2; exit 1 ;;
esac

rm -rf dist_raw build

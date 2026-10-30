#!/usr/bin/env bash
# Download the prebuilt wgpu-native release used by the optional GPU backend
# (cmake -DNNW_ENABLE_WEBGPU=ON). Installs into third_party/wgpu-native.
set -euo pipefail

VERSION="${WGPU_NATIVE_VERSION:-v29.0.1.1}"
case "$(uname -s)-$(uname -m)" in
  Linux-x86_64) ASSET="wgpu-linux-x86_64-release.zip" ;;
  Linux-aarch64) ASSET="wgpu-linux-aarch64-release.zip" ;;
  Darwin-arm64) ASSET="wgpu-macos-aarch64-release.zip" ;;
  Darwin-x86_64) ASSET="wgpu-macos-x86_64-release.zip" ;;
  *) echo "unsupported platform; download wgpu-native manually from" \
          "https://github.com/gfx-rs/wgpu-native/releases" >&2; exit 1 ;;
esac

dest="$(cd "$(dirname "$0")/.." && pwd)/third_party/wgpu-native"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
curl -fL "https://github.com/gfx-rs/wgpu-native/releases/download/${VERSION}/${ASSET}" \
  -o "$tmp/$ASSET"
rm -rf "$dest" && mkdir -p "$dest"
unzip -q "$tmp/$ASSET" -d "$dest"
echo "wgpu-native ${VERSION} installed in ${dest}"

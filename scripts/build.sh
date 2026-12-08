#!/bin/sh
# Build the Rust core to WASM and assemble the web app + Chrome extension.
set -e
[ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
cd "$(dirname "$0")/.."
RUSTC_BOOTSTRAP=1 cargo build --release -p tn-core --target wasm32-unknown-unknown -Z build-std=std,panic_abort --offline
cp target/wasm32-unknown-unknown/release/tn_core.wasm web/tn_core.wasm
rm -rf extension/app && mkdir -p extension/app
cp -R web/index.html web/style.css web/icon.svg web/tn_core.wasm web/js extension/app/
# PNG icon for the Chrome toolbar (rendered from the SVG with macOS's sips/qlmanage if present)
if [ ! -f web/icon128.png ] && command -v qlmanage >/dev/null; then
  qlmanage -t -s 128 -o /tmp web/icon.svg >/dev/null 2>&1 && mv /tmp/icon.svg.png web/icon128.png || true
fi
[ -f web/icon128.png ] && cp web/icon128.png extension/app/icon128.png
ls -la web/tn_core.wasm
echo "web app: web/   extension (load unpacked): extension/"

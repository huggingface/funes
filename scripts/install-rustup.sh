#!/bin/sh
set -eu

# Both Linux release targets build on x86_64, including the aarch64 cross build.
url=https://static.rust-lang.org/rustup/archive/1.29.3/x86_64-unknown-linux-gnu/rustup-init
sha256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
cd "$RUNNER_TEMP"
curl --retry 10 --retry-connrefused -fsSL "$url" -o rustup-init
echo "$sha256  rustup-init" | sha256sum -c -
chmod +x rustup-init
./rustup-init -y --no-modify-path --default-toolchain none
echo "$HOME/.cargo/bin" >> "$GITHUB_PATH"

#!/usr/bin/env bash
# Cross-build the legacy Windows packages from macOS or Linux.
#
#   tools/build-legacy.sh xp      # i686-win7-windows-msvc + thunk (Windows XP SP3 32-bit and up)
#   tools/build-legacy.sh win7    # x86_64-win7-windows-msvc, static CRT (Windows 7 x64 and up)
#
# Extra arguments go to cargo, e.g. `tools/build-legacy.sh xp --example tract_smoke`.
#
# Needs: rustup nightly with rust-src, cargo-xwin (`cargo install cargo-xwin`),
# LLVM's clang-cl / lld-link / llvm-lib on PATH (Homebrew: `brew install llvm`),
# plus curl and 7z.
#
# On Windows itself none of this is needed: run the cargo command from the
# README (see .github/workflows/offline-packages.yml). This script exists
# because lld-link and cargo-xwin differ from MSVC's link.exe in two ways that
# break thunk-rs:
#
#  1. cargo-xwin passes the Windows SDK/CRT folders as `-Lnative`, which wins
#     over the VC-LTL folder that build.rs adds, so the exe would import the
#     UCRT (api-ms-win-crt-*.dll, VCRUNTIME140.dll) that XP does not have.
#     Here they go in the LIB variable instead, which is searched last.
#  2. link.exe loads every .obj before searching libraries; lld-link goes in
#     command-line order, and thunk-rs puts YY-Thunks' object last, so its
#     replacement imports clash with kernel32.lib's ("duplicate symbol").
#     Here the same object is also passed up front with -Zpre-link-arg
#     (lld-link ignores the second mention of the same file).
set -euo pipefail

# Keep in step with the versions thunk-rs pins (thunk-rs 0.3.5), and with
# .github/workflows/offline-packages.yml. Their code is linked into the exe,
# so the archives are checked against pinned hashes.
VC_LTL_VERSION=5.2.2
VC_LTL_SHA256=04aa46a7d2af655bcf42c4937504525eb7e66a75910ed42fd25a1cdcec587df0
YY_THUNKS_VERSION=1.1.7
YY_THUNKS_SHA256=c3066f3f074ebc2a89b2def5f427bdea238dee17349d2bab579af519781691ab

flavour=${1:-}
shift || true

case "$flavour" in
xp)
    target=i686-win7-windows-msvc
    features=(--no-default-features --features xp)
    xwin_arch=x86
    yy_arch=x86
    ;;
win7)
    target=x86_64-win7-windows-msvc
    features=(--no-default-features)
    xwin_arch=x86_64
    ;;
*)
    echo "usage: $0 xp|win7 [cargo args...]" >&2
    exit 2
    ;;
esac

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/target/legacy}"
export XWIN_ARCH="$xwin_arch"

# Let cargo-xwin download the SDK (first run only) and describe its setup.
eval "$(cargo xwin env --target "$target")"

target_env=$(echo "$target" | tr 'a-z-' 'A-Z_')
rustflags_var="CARGO_TARGET_${target_env}_RUSTFLAGS"

if [[ "$flavour" == xp ]]; then
    deps="$CARGO_TARGET_DIR/legacy-deps"
    mkdir -p "$deps"

    sha256() {
        if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1
    }
    fetch() { # url, sha256, unpack dir
        if [[ ! -d "$deps/$3" ]]; then
            curl -fsSL -o "$deps/$3.archive" "$1"
            local actual
            actual=$(sha256 "$deps/$3.archive")
            if [[ "$actual" != "$2" ]]; then
                echo "checksum mismatch for $1: got $actual, expected $2" >&2
                rm -f "$deps/$3.archive"
                exit 1
            fi
            (cd "$deps" && 7z x -y "$3.archive" "-o$3" >/dev/null)
        fi
    }
    fetch "https://github.com/Chuyu-Team/VC-LTL5/releases/download/v$VC_LTL_VERSION/VC-LTL-Binary.7z" \
        "$VC_LTL_SHA256" "VC-LTL-$VC_LTL_VERSION"
    fetch "https://github.com/Chuyu-Team/YY-Thunks/releases/download/v$YY_THUNKS_VERSION/YY-Thunks-Objs.zip" \
        "$YY_THUNKS_SHA256" "YY-Thunks-$YY_THUNKS_VERSION"

    # thunk-rs reads these instead of downloading into OUT_DIR.
    export VC_LTL="$deps/VC-LTL-$VC_LTL_VERSION"
    export YY_THUNKS="$deps/YY-Thunks-$YY_THUNKS_VERSION"
    yy_obj="$YY_THUNKS/objs/$yy_arch/YY_Thunks_for_WinXP.obj"

    # Point 1 and 2 above: no -Lnative (LIB from `cargo xwin env` still
    # covers the SDK), and YY-Thunks first. The encoded form (flags separated
    # by 0x1f) keeps a path with spaces in one piece; with --target it only
    # applies to target crates, like the per-target variable it replaces.
    unset "$rustflags_var"
    CARGO_ENCODED_RUSTFLAGS=$(printf '%s\x1f%s' -Clinker-flavor=lld-link "-Zpre-link-arg=$yy_obj")
    export CARGO_ENCODED_RUSTFLAGS
else
    # No thunk here; link the CRT statically so a bare Windows 7 does not
    # need the VC++ redistributable / UCRT update.
    export "$rustflags_var"="${!rustflags_var} -C target-feature=+crt-static"
fi

cargo +nightly build --release -Zbuild-std=std,panic_abort \
    --target "$target" "${features[@]}" "$@"

echo
echo "Built into $CARGO_TARGET_DIR/$target/release/"

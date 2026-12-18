fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    // Windows XP / 7 builds (`--features xp`, normally with the
    // i686-win7-windows-msvc target). thunk-rs links VC-LTL5 in place of the
    // modern CRT, links the YY-Thunks object that backfills the Vista+ APIs
    // Rust's std imports, and sets the subsystem version to 5.01 so XP will
    // load the exe.
    //
    // It needs the VC_LTL and YY_THUNKS env vars pointing at unpacked copies,
    // or `curl` and `7z` on PATH to fetch them into OUT_DIR. thunk-rs itself
    // skips (with a warning) any target that is not windows-msvc.
    #[cfg(feature = "xp")]
    {
        for var in ["VC_LTL", "VC_LTL_URL", "YY_THUNKS", "YY_THUNKS_URL"] {
            println!("cargo:rerun-if-env-changed={var}");
        }
        thunk::thunk();
    }
}

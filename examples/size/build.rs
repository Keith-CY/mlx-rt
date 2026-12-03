//! Has the linker write a map of the executable (`size.map` in this package's `OUT_DIR`), from
//! which `tools/size_report.py` tells what MLX, mlx-c, the runtime layer and Rust code take.
fn main() {
    let out = std::env::var("OUT_DIR").unwrap();
    println!("cargo:rustc-link-arg-bins=-Wl,-map,{out}/size.map");
    println!("cargo:rerun-if-changed=build.rs");
}

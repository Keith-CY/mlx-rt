# settle_memory on main's model and this change's (2211518)

Apple M3 Ultra 256 GB, macOS 26.4.1: `cargo test -p qwen35 --test settle_memory -- --nocapture`, the test of 4308bca, with main's `examples/qwen35/src/model.rs` (6bc95f8) and with this change's. The bound is 878,752 bytes (the plain step's and half the state of the eight sequences).

| model | plain step | one with proposed tokens | all but one | test |
|---|---:|---:|---:|---|
| main (6bc95f8) | 160 | 1,561,152 | 812,480 | fails |
| this change | 160 | 184,896 | 615,872 | passes |

Bytes MLX holds between the step's tokens and its settling beyond what the step leaves; the state of one sequence is 219,648 bytes.

# What a step takes beyond what MLX holds before and after it, main (6bc95f8)

Apple M3 Ultra 256 GB, macOS 26.4.1, Qwen3.5-9B-4bit: `verify_parts <model> --memory --sequences 1,4,8 --proposed 2,10` (examples/qwen35; this change's `verify_parts`, built with main's `model.rs`), release build. Each layout measured twice after a plain step of the same sequences, the second time shown.

context of 576 positions; MiB a step takes beyond what MLX holds before and after it

| sequences | step | MiB beyond | MLX active before, MiB |
|---:|---|---:|---:|
| 1 | plain | 32.1 | 4878 |
| 1 | 1 with 2 proposed | 75.9 | 4878 |
| 1 | 1 with 10 proposed | 101.2 | 4878 |
| 4 | plain | 110.6 | 5098 |
| 4 | plain, rows in another order than the step before | 210.1 | 5098 |
| 4 | 3 plain, 1 with 2 proposed (its row moved last) | 608.6 | 5098 |
| 4 | 2 plain, 2 with 2 proposed | 624.5 | 5098 |
| 4 | 1 plain, 3 with 2 proposed | 638.3 | 5098 |
| 4 | 4 with 2 proposed | 289.5 | 5098 |
| 4 | 3 plain, 1 with 10 proposed (its row moved last) | 625.4 | 5098 |
| 4 | 2 plain, 2 with 10 proposed | 677.7 | 5098 |
| 4 | 1 plain, 3 with 10 proposed | 706.4 | 5098 |
| 4 | 4 with 10 proposed | 422.3 | 5098 |
| 8 | plain | 219.3 | 5391 |
| 8 | plain, rows in another order than the step before | 387.1 | 5391 |
| 8 | 7 plain, 1 with 2 proposed (its row moved last) | 1203.7 | 5391 |
| 8 | 4 plain, 4 with 2 proposed | 1235.2 | 5391 |
| 8 | 1 plain, 7 with 2 proposed | 1283.1 | 5391 |
| 8 | 8 with 2 proposed | 576.6 | 5391 |
| 8 | 7 plain, 1 with 10 proposed (its row moved last) | 1222.6 | 5391 |
| 8 | 4 plain, 4 with 10 proposed | 1302.7 | 5391 |
| 8 | 1 plain, 7 with 10 proposed | 1374.6 | 5391 |
| 8 | 8 with 10 proposed | 676.2 | 5391 |


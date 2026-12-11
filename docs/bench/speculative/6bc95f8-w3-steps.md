# Steps of workload 3 with prompt lookup on, main (6bc95f8)

From a build with a temporary trace of every step the batcher measures (not kept); MiB. `kind`: D a decoding step, P one that reads prompts, L a prompt read alone, C (where the build has the kind) a decoding step with proposed tokens. A decoding step sent ahead is measured while the step before it runs.

## Steps with proposed tokens beside other sequences

| step | kind | running | one token | with proposed | their tokens | prompt tokens | MLX active before | after | MLX peak | taken beyond | MLX cache | cache limit | footprint | kernel's max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1747 | D | 4 | 1 | 3 | 6 | 0 | 6452 | 6367 | 6999 | 547 | 144 | 144 | 7222 | 7558 |
| 2574 | D | 7 | 1 | 6 | 18 | 0 | 6316 | 6166 | 7303 | 987 | 572 | 560 | 7835 | 7835 |

## Where the kernel's maximum footprint rose in workload 3

| step | kind | running | one token | with proposed | their tokens | prompt tokens | MLX active before | after | MLX peak | taken beyond | MLX cache | cache limit | footprint | kernel's max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2574 | D | 7 | 1 | 6 | 18 | 0 | 6316 | 6166 | 7303 | 987 | 572 | 560 | 7835 | 7835 |
| 2590 | P | 8 | 0 | 0 | 0 | 384 | 5865 | 6169 | 6475 | 306 | 0 | 992 | 6918 | 6985 |
| 2600 | P | 8 | 0 | 0 | 0 | 375 | 5915 | 6219 | 6622 | 402 | 0 | 992 | 7126 | 7146 |
| 2615 | P | 8 | 1 | 0 | 0 | 212 | 6267 | 6332 | 6508 | 176 | 0 | 992 | 7214 | 7231 |
| 2648 | D | 8 | 8 | 0 | 0 | 0 | 6533 | 6884 | 6916 | 32 | 206 | 992 | 7526 | 7526 |
| 2870 | D | 7 | 7 | 0 | 0 | 0 | 6848 | 6919 | 7038 | 119 | 675 | 992 | 7969 | 7969 |
| 2871 | D | 0 | 7 | 0 | 0 | 0 | 6919 | 6832 | 6919 | 0 | 778 | 992 | 8046 | 8046 |
| 3115 | D | 7 | 7 | 0 | 0 | 0 | 6849 | 6919 | 7038 | 119 | 709 | 992 | 8019 | 8019 |
| 3116 | D | 7 | 7 | 0 | 0 | 0 | 6919 | 6832 | 6919 | 0 | 812 | 992 | 8081 | 8081 |

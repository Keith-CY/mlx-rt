# Rows of an n-gram table read through `RowTable`

Measured on an Apple M6 32 GB with `ngram_rows_bench` (`crates/mlx-rt/examples`), on the hashed
n-gram table of a Qwen4-35B-A3B checkpoint: 128 parts of 1,250,028 rows, each row 64 bytes of
packed elements, 8 of scales and 8 of biases in three arrays (12.8 GB), 16 rows a token. Row
numbers are random and distinct. "Before" is `RowTable` as it was (threads started per call by
the number of reads, nothing kept between calls); "after" is this change. The raw outputs are
`warm.txt`, `cold.txt` and `token.txt`.

## Rows that the file cache has

Median of the calls, ms. `with_readers(16)` in every column but the first.

| tokens | before, 1 reader | before | after | after, row cache of 2^21 rows | records, no row cache |
|---|---|---|---|---|---|
| 1 | 0.0144 | 0.0570 | 0.0136 | 0.0002 | 0.0047 |
| 16 | 0.212 | 0.517 | 0.215 | 0.0011 | 0.071 |
| 256 | 3.48 | 7.85 | 3.51 | 0.021 | 1.17 |
| 1,024 | 19.8 | 33.2 | 19.5 | 0.090 | 4.77 |
| 4,096 | 75.0 | 124.4 | 74.8 | 0.78 | 28.2 |
| 16,384 | 230 | 350 | 224 | 5.1 | 102 |

A table with readers no longer pays for them when the file cache answers: it reads alone, as a
table without readers does. A row cache answers in 5 to 20 ns a row.

## A prompt's rows, not all in the file cache

The files were pushed out of the file cache by another process's memory before each line, which
leaves a different share of the pages behind each time; the time for each page that was read from
the disk is what compares.

| | µs per page read, 16 readers | 32 readers |
|---|---|---|
| before | 6.1 to 7.8 | 4.3 to 6.7 |
| after | 6.3 to 9.2 | 4.2 to 7.2 |
| after, one record per row | 5.5 to 5.9 | 4.2 to 4.6 |

The disk bounds these, and the change does not move them. One record per row reads fewer pages:
16,270 instead of 45,800 for 1,024 tokens, 223,600 instead of 365,800 for 16,384. From a file
cache that had next to nothing of them, with 16 readers:

| tokens | three arrays (before) | one record per row | file cache grew by |
|---|---|---|---|
| 1,024 | 275 ms | 95 ms | 709 MiB against 253 MiB |
| 4,096 | 623 ms (47 % there) | 354 ms | 1,246 MiB against 985 MiB |
| 16,384 | 2,040 ms (11 % there) | 1,220 ms | 5,104 MiB against 3,496 MiB |

Without the file cache (`without_file_cache`, 32 readers, row cache): 16,384 tokens in 1.55 s as
three arrays and 0.99 s as records, 5.4 and 4.5 µs a page, and the file cache does not grow; the
same rows again come from the row cache in 8 to 10 ms.

## The rows of one token, some not in the file cache

Median, ms; 16 readers; the pause is the time without a read before each call.

| | no pause | 24 ms pause |
|---|---|---|
| before | 2.75 | 3.12 |
| after | 0.50 | 0.64 |
| after, one record per row | 0.34 | 0.52 |
| the same rows again, row cache | 0.0001 | 0.0001 |

Unpacking a token's 16 rows on the host takes 1.2 to 1.6 µs, and 10 µs after a 24 ms pause.

A small read every 10 ms beside a token's rows every 24 ms, to keep the disk from idling, moved
the median from 0.448 to 0.431 ms and the worst of 300 from 5.1 to 0.57 ms (records: 0.319 to
0.303, 0.61 to 0.37). It is not in the library.

## Reading ahead

`prefetch` of 4,096 tokens' rows returns in 0.01 to 0.03 ms; the rows are all in the row cache
0.34 to 0.49 s later (0.25 to 0.28 s as records), and reading them then takes 1.3 ms.

## Memory

A row cache of 2^21 rows is 184 MiB when full (80 bytes of a row and 12 beside it), taken as rows
come in: after 16,384 tokens' rows, read six times over at growing lengths, the process had 239
MiB resident against 181 MiB without the cache. Of 3.48 M rows asked for, 3.14 M were in it.

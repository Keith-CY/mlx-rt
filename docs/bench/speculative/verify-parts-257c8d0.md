context of 576 positions, 30 steps each, milliseconds per step

| plain decoding step | built | sent | waited for | one at a time | sent ahead |
|---|---:|---:|---:|---:|---:|
| 1 sequences | 0.44 | 4.69 | 4.28 | 9.40 | 7.29 |
| 2 sequences | 0.42 | 5.80 | 4.84 | 11.06 | 8.74 |
| 4 sequences | 0.39 | 8.00 | 6.40 | 14.78 | 11.60 |
| 8 sequences | 0.38 | 9.13 | 6.56 | 16.07 | 13.14 |
| 16 sequences | 0.40 | 16.59 | 8.86 | 25.85 | 22.96 |
| 24 sequences | 0.41 | 33.38 | 13.62 | 47.41 | 43.82 |
| 32 sequences | 1.49 | 33.95 | 14.04 | 49.48 | 44.72 |
| 48 sequences | 0.43 | 58.05 | 25.64 | 84.12 | 79.91 |

### 1 sequences

| whole step | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain | 0.39 | 4.70 | 4.23 | 9.31 | 1.00 × |
| 1 proposed each, state settled | 0.51 | 6.94 | 4.08 | 11.53 | 1.24 × |
| 1 proposed each, not settled | 0.38 | 5.54 | 5.13 | 11.05 | 1.19 × |
| 2 proposed each, state settled | 0.50 | 8.18 | 4.85 | 13.53 | 1.45 × |
| 2 proposed each, not settled | 0.38 | 6.53 | 6.14 | 13.05 | 1.40 × |
| 4 proposed each, state settled | 0.51 | 9.14 | 5.39 | 15.04 | 1.62 × |
| 4 proposed each, not settled | 0.39 | 7.34 | 6.88 | 14.61 | 1.57 × |
| 10 proposed each, state settled | 0.51 | 14.96 | 8.94 | 24.41 | 2.62 × |
| 10 proposed each, not settled | 0.40 | 11.79 | 11.59 | 23.78 | 2.55 × |

| part alone | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain: 24 recurrent mixers | 0.23 | 0.96 | 1.20 | 2.39 |  |
| plain: 8 attention mixers | 0.09 | 0.33 | 0.55 | 0.96 |  |
| plain: 32 MLPs and their norms | 0.05 | 1.31 | 3.39 | 4.75 |  |
| plain: head: norm, output layer, greedy pick | 0.00 | 0.03 | 0.98 | 1.01 |  |
| 1 proposed each: 24 recurrent mixers | 0.26 | 1.26 | 1.51 | 3.03 | 1.27 × |
| 1 proposed each: 8 attention mixers | 0.10 | 0.33 | 0.68 | 1.11 | 1.15 × |
| 1 proposed each: 32 MLPs and their norms | 0.05 | 1.46 | 4.07 | 5.57 | 1.17 × |
| 1 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.05 | 1.07 | 1.12 | 1.11 × |
| 2 proposed each: 24 recurrent mixers | 0.24 | 1.30 | 1.93 | 3.47 | 1.45 × |
| 2 proposed each: 8 attention mixers | 0.09 | 0.32 | 0.79 | 1.20 | 1.25 × |
| 2 proposed each: 32 MLPs and their norms | 0.05 | 1.70 | 4.93 | 6.68 | 1.41 × |
| 2 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 1.25 | 1.29 | 1.28 × |
| 4 proposed each: 24 recurrent mixers | 0.23 | 1.29 | 2.18 | 3.70 | 1.54 × |
| 4 proposed each: 8 attention mixers | 0.09 | 0.32 | 0.89 | 1.29 | 1.34 × |
| 4 proposed each: 32 MLPs and their norms | 0.05 | 1.89 | 5.50 | 7.45 | 1.57 × |
| 4 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.05 | 1.32 | 1.37 | 1.35 × |
| 10 proposed each: 24 recurrent mixers | 0.27 | 2.04 | 3.31 | 5.62 | 2.35 × |
| 10 proposed each: 8 attention mixers | 0.09 | 0.33 | 1.96 | 2.38 | 2.48 × |
| 10 proposed each: 32 MLPs and their norms | 0.06 | 2.96 | 9.33 | 12.35 | 2.60 × |
| 10 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 2.13 | 2.16 | 2.14 × |

### 8 sequences

| whole step | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain | 0.51 | 9.04 | 6.45 | 16.00 | 1.00 × |
| 1 proposed each, state settled | 0.68 | 17.80 | 8.19 | 26.67 | 1.67 × |
| 1 proposed each, not settled | 0.56 | 14.23 | 10.41 | 25.19 | 1.57 × |
| 2 proposed each, state settled | 0.76 | 32.82 | 13.22 | 46.80 | 2.92 × |
| 2 proposed each, not settled | 0.56 | 26.98 | 17.28 | 44.82 | 2.80 × |
| 4 proposed each, state settled | 0.72 | 56.12 | 23.92 | 80.76 | 5.05 × |
| 4 proposed each, not settled | 0.56 | 46.61 | 31.56 | 78.73 | 4.92 × |
| 10 proposed each, state settled | 0.70 | 85.72 | 29.15 | 115.56 | 7.22 × |
| 10 proposed each, not settled | 0.58 | 68.83 | 43.41 | 112.82 | 7.05 × |
| 4 plain, 4 with 4 proposed, state settled | 0.99 | 40.53 | 8.05 | 49.57 | 3.10 × |
| 4 plain, 4 with 4 proposed, not settled | 0.83 | 32.14 | 13.96 | 46.94 | 2.93 × |
| 1 to 8 proposed, one each, state settled | 0.78 | 59.72 | 22.51 | 83.00 | 5.19 × |
| 1 to 8 proposed, one each, not settled | 0.65 | 48.11 | 31.71 | 80.47 | 5.03 × |

| part alone | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain: 24 recurrent mixers | 0.28 | 1.10 | 3.60 | 4.98 |  |
| plain: 8 attention mixers | 0.11 | 0.35 | 1.45 | 1.90 |  |
| plain: 32 MLPs and their norms | 0.06 | 1.89 | 5.52 | 7.47 |  |
| plain: head: norm, output layer, greedy pick | 0.00 | 0.03 | 1.32 | 1.35 |  |
| 1 proposed each: 24 recurrent mixers | 0.28 | 2.41 | 4.18 | 6.87 | 1.38 × |
| 1 proposed each: 8 attention mixers | 0.10 | 0.35 | 2.38 | 2.83 | 1.49 × |
| 1 proposed each: 32 MLPs and their norms | 0.06 | 2.99 | 9.39 | 12.44 | 1.66 × |
| 1 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 2.14 | 2.18 | 1.61 × |
| 2 proposed each: 24 recurrent mixers | 0.35 | 6.04 | 9.47 | 15.86 | 3.19 × |
| 2 proposed each: 8 attention mixers | 0.12 | 0.43 | 5.08 | 5.63 | 2.96 × |
| 2 proposed each: 32 MLPs and their norms | 0.07 | 5.39 | 17.89 | 23.36 | 3.13 × |
| 2 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 4.06 | 4.09 | 3.02 × |
| 4 proposed each: 24 recurrent mixers | 0.31 | 7.22 | 15.00 | 22.52 | 4.53 × |
| 4 proposed each: 8 attention mixers | 0.15 | 0.44 | 7.30 | 7.89 | 4.14 × |
| 4 proposed each: 32 MLPs and their norms | 0.08 | 9.74 | 33.36 | 43.17 | 5.78 × |
| 4 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 7.72 | 7.75 | 5.73 × |
| 10 proposed each: 24 recurrent mixers | 0.30 | 9.04 | 14.65 | 24.00 | 4.82 × |
| 10 proposed each: 8 attention mixers | 0.12 | 0.40 | 10.47 | 11.00 | 5.77 × |
| 10 proposed each: 32 MLPs and their norms | 0.08 | 23.10 | 37.91 | 61.09 | 8.18 × |
| 10 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 11.38 | 11.42 | 8.44 × |
| 4 plain, 4 with 4 proposed: 24 recurrent mixers | 0.57 | 7.50 | 6.95 | 15.02 | 3.02 × |
| 4 plain, 4 with 4 proposed: 8 attention mixers | 0.11 | 0.42 | 5.07 | 5.60 | 2.94 × |
| 4 plain, 4 with 4 proposed: 32 MLPs and their norms | 0.07 | 5.39 | 17.90 | 23.35 | 3.13 × |
| 4 plain, 4 with 4 proposed: head: norm, output layer, greedy pick | 0.00 | 0.04 | 4.07 | 4.11 | 3.04 × |
| 1 to 8 proposed, one each: 24 recurrent mixers | 0.44 | 11.44 | 14.13 | 26.01 | 5.23 × |
| 1 to 8 proposed, one each: 8 attention mixers | 0.16 | 0.47 | 7.52 | 8.15 | 4.28 × |
| 1 to 8 proposed, one each: 32 MLPs and their norms | 0.08 | 9.79 | 33.42 | 43.30 | 5.79 × |
| 1 to 8 proposed, one each: head: norm, output layer, greedy pick | 0.01 | 0.06 | 7.64 | 7.71 | 5.70 × |


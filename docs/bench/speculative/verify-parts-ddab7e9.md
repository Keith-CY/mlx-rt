context of 576 positions, 30 steps each, milliseconds per step

| plain decoding step | built | sent | waited for | one at a time | sent ahead |
|---|---:|---:|---:|---:|---:|
| 1 sequences | 0.40 | 4.68 | 4.31 | 9.39 | 7.30 |
| 2 sequences | 0.38 | 5.78 | 4.87 | 11.03 | 8.75 |
| 4 sequences | 0.38 | 7.94 | 6.29 | 14.62 | 11.67 |
| 8 sequences | 0.42 | 9.12 | 6.54 | 16.08 | 13.13 |
| 16 sequences | 0.41 | 16.64 | 8.86 | 25.91 | 22.94 |
| 24 sequences | 0.40 | 33.46 | 13.67 | 47.53 | 44.11 |
| 32 sequences | 2.64 | 34.91 | 14.00 | 51.55 | 45.24 |
| 48 sequences | 0.44 | 58.47 | 25.74 | 84.65 | 80.43 |

### 1 sequences

| whole step | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain | 0.40 | 4.78 | 4.32 | 9.50 | 1.00 × |
| 1 proposed each, state kept after every token | 0.57 | 6.11 | 5.19 | 11.86 | 1.25 × |
| 1 proposed each, then the state put back | | | | 0.58 | |
| 1 proposed each, state kept after none | 0.37 | 5.60 | 5.27 | 11.24 | 1.18 × |
| 2 proposed each, state kept after every token | 0.72 | 7.30 | 6.21 | 14.24 | 1.50 × |
| 2 proposed each, then the state put back | | | | 0.60 | |
| 2 proposed each, state kept after none | 0.36 | 6.53 | 6.24 | 13.13 | 1.38 × |
| 4 proposed each, state kept after every token | 1.05 | 9.19 | 6.15 | 16.39 | 1.73 × |
| 4 proposed each, then the state put back | | | | 0.66 | |
| 4 proposed each, state kept after none | 0.37 | 7.44 | 6.97 | 14.78 | 1.56 × |
| 10 proposed each, state kept after every token | 2.00 | 15.93 | 9.25 | 27.18 | 2.86 × |
| 10 proposed each, then the state put back | | | | 0.82 | |
| 10 proposed each, state kept after none | 0.36 | 11.60 | 11.41 | 23.37 | 2.46 × |

| part alone | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain: 24 recurrent mixers | 0.25 | 0.92 | 1.25 | 2.41 |  |
| plain: 8 attention mixers | 0.10 | 0.31 | 0.54 | 0.95 |  |
| plain: 32 MLPs and their norms | 0.05 | 1.27 | 3.38 | 4.71 |  |
| plain: head: norm, output layer, greedy pick | 0.00 | 0.03 | 0.97 | 1.00 |  |
| 1 proposed each: 24 recurrent mixers | 0.39 | 1.54 | 1.35 | 3.28 | 1.36 × |
| 1 proposed each: 8 attention mixers | 0.09 | 0.31 | 0.66 | 1.07 | 1.12 × |
| 1 proposed each: 32 MLPs and their norms | 0.05 | 1.41 | 4.02 | 5.47 | 1.16 × |
| 1 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 1.03 | 1.07 | 1.07 × |
| 1 proposed each: 24 recurrent mixers, state kept after none | 0.21 | 1.31 | 1.65 | 3.17 | 1.31 × |
| 2 proposed each: 24 recurrent mixers | 0.56 | 1.72 | 2.14 | 4.42 | 1.83 × |
| 2 proposed each: 8 attention mixers | 0.10 | 0.32 | 0.80 | 1.23 | 1.29 × |
| 2 proposed each: 32 MLPs and their norms | 0.05 | 1.66 | 4.90 | 6.61 | 1.40 × |
| 2 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 1.24 | 1.27 | 1.27 × |
| 2 proposed each: 24 recurrent mixers, state kept after none | 0.22 | 1.34 | 2.13 | 3.69 | 1.53 × |
| 4 proposed each: 24 recurrent mixers | 0.89 | 2.14 | 2.45 | 5.48 | 2.27 × |
| 4 proposed each: 8 attention mixers | 0.09 | 0.32 | 0.89 | 1.30 | 1.37 × |
| 4 proposed each: 32 MLPs and their norms | 0.05 | 1.83 | 5.51 | 7.39 | 1.57 × |
| 4 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 1.28 | 1.31 | 1.31 × |
| 4 proposed each: 24 recurrent mixers, state kept after none | 0.22 | 1.33 | 2.44 | 3.99 | 1.65 × |
| 10 proposed each: 24 recurrent mixers | 2.23 | 4.87 | 3.06 | 10.17 | 4.21 × |
| 10 proposed each: 8 attention mixers | 0.28 | 0.89 | 1.72 | 2.90 | 3.05 × |
| 10 proposed each: 32 MLPs and their norms | 0.07 | 2.94 | 9.35 | 12.36 | 2.63 × |
| 10 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 2.14 | 2.17 | 2.16 × |
| 10 proposed each: 24 recurrent mixers, state kept after none | 0.25 | 1.32 | 4.26 | 5.83 | 2.41 × |

### 8 sequences

| whole step | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain | 0.38 | 9.00 | 6.50 | 15.88 | 1.00 × |
| 1 proposed each, state kept after every token | 0.98 | 16.20 | 9.74 | 26.92 | 1.69 × |
| 1 proposed each, then the state put back | | | | 2.32 | |
| 1 proposed each, state kept after none | 0.37 | 14.10 | 10.50 | 24.97 | 1.57 × |
| 2 proposed each, state kept after every token | 1.55 | 30.44 | 16.63 | 48.61 | 3.06 × |
| 2 proposed each, then the state put back | | | | 2.55 | |
| 2 proposed each, state kept after none | 0.38 | 27.30 | 17.55 | 45.24 | 2.85 × |
| 4 proposed each, state kept after every token | 2.67 | 57.27 | 25.89 | 85.83 | 5.40 × |
| 4 proposed each, then the state put back | | | | 2.93 | |
| 4 proposed each, state kept after none | 0.39 | 47.07 | 31.84 | 79.30 | 4.99 × |
| 10 proposed each, state kept after every token | 6.20 | 93.84 | 32.45 | 132.49 | 8.34 × |
| 10 proposed each, then the state put back | | | | 20.89 | |
| 10 proposed each, state kept after none | 2.51 | 71.32 | 42.90 | 116.73 | 7.35 × |
| 4 plain, 4 with 4 proposed, state kept after every token | 7.88 | 42.06 | 11.80 | 61.75 | 3.89 × |
| 4 plain, 4 with 4 proposed, then the state put back | | | | 5.15 | |
| 4 plain, 4 with 4 proposed, state kept after none | 3.90 | 37.29 | 14.19 | 55.38 | 3.49 × |
| 1 to 8 proposed, one each, state kept after every token | 19.56 | 98.35 | 2.29 | 120.19 | 7.57 × |
| 1 to 8 proposed, one each, then the state put back | | | | 9.05 | |
| 1 to 8 proposed, one each, state kept after none | 9.16 | 95.13 | 1.58 | 105.87 | 6.67 × |

| part alone | built | sent | waited for | in all | against plain |
|---|---:|---:|---:|---:|---:|
| plain: 24 recurrent mixers | 0.89 | 3.49 | 1.75 | 6.13 |  |
| plain: 8 attention mixers | 0.29 | 0.96 | 1.11 | 2.36 |  |
| plain: 32 MLPs and their norms | 0.29 | 3.07 | 4.72 | 8.08 |  |
| plain: head: norm, output layer, greedy pick | 0.01 | 0.13 | 1.32 | 1.46 |  |
| 1 proposed each: 24 recurrent mixers | 1.80 | 4.20 | 3.70 | 9.70 | 1.58 × |
| 1 proposed each: 8 attention mixers | 0.20 | 0.63 | 2.20 | 3.04 | 1.29 × |
| 1 proposed each: 32 MLPs and their norms | 0.07 | 3.06 | 9.53 | 12.66 | 1.57 × |
| 1 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.05 | 2.17 | 2.22 | 1.52 × |
| 1 proposed each: 24 recurrent mixers, state kept after none | 0.24 | 1.57 | 5.36 | 7.17 | 1.17 × |
| 2 proposed each: 24 recurrent mixers | 1.39 | 6.10 | 9.67 | 17.17 | 2.80 × |
| 2 proposed each: 8 attention mixers | 0.13 | 0.42 | 5.00 | 5.55 | 2.35 × |
| 2 proposed each: 32 MLPs and their norms | 0.09 | 5.47 | 18.04 | 23.60 | 2.92 × |
| 2 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 4.13 | 4.17 | 2.86 × |
| 2 proposed each: 24 recurrent mixers, state kept after none | 1.02 | 5.89 | 9.62 | 16.53 | 2.70 × |
| 4 proposed each: 24 recurrent mixers | 3.51 | 13.19 | 13.55 | 30.25 | 4.93 × |
| 4 proposed each: 8 attention mixers | 0.13 | 0.39 | 6.79 | 7.31 | 3.10 × |
| 4 proposed each: 32 MLPs and their norms | 0.09 | 9.79 | 33.47 | 43.35 | 5.37 × |
| 4 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.04 | 7.74 | 7.77 | 5.33 × |
| 4 proposed each: 24 recurrent mixers, state kept after none | 0.23 | 6.79 | 16.45 | 23.46 | 3.83 × |
| 10 proposed each: 24 recurrent mixers | 6.11 | 24.18 | 11.43 | 41.73 | 6.81 × |
| 10 proposed each: 8 attention mixers | 0.13 | 0.39 | 10.48 | 11.00 | 4.67 × |
| 10 proposed each: 32 MLPs and their norms | 0.08 | 23.21 | 38.05 | 61.35 | 7.59 × |
| 10 proposed each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 11.42 | 11.46 | 7.85 × |
| 10 proposed each: 24 recurrent mixers, state kept after none | 0.27 | 6.69 | 19.08 | 26.04 | 4.25 × |
| 4 plain, 4 with 4 proposed: 24 recurrent mixers | 3.49 | 11.80 | 5.83 | 21.11 | 3.44 × |
| 4 plain, 4 with 4 proposed: 8 attention mixers | 0.18 | 0.62 | 4.71 | 5.52 | 2.34 × |
| 4 plain, 4 with 4 proposed: 32 MLPs and their norms | 0.09 | 5.48 | 18.05 | 23.62 | 2.92 × |
| 4 plain, 4 with 4 proposed: head: norm, output layer, greedy pick | 0.00 | 0.03 | 4.08 | 4.11 | 2.82 × |
| 4 plain, 4 with 4 proposed: 24 recurrent mixers, state kept after none | 1.35 | 10.51 | 6.25 | 18.12 | 2.96 × |
| 1 to 8 proposed, one each: 24 recurrent mixers | 8.12 | 32.09 | 2.11 | 42.32 | 6.90 × |
| 1 to 8 proposed, one each: 8 attention mixers | 0.14 | 0.42 | 7.14 | 7.70 | 3.26 × |
| 1 to 8 proposed, one each: 32 MLPs and their norms | 0.09 | 9.81 | 33.63 | 43.54 | 5.39 × |
| 1 to 8 proposed, one each: head: norm, output layer, greedy pick | 0.00 | 0.03 | 7.68 | 7.72 | 5.29 × |
| 1 to 8 proposed, one each: 24 recurrent mixers, state kept after none | 2.21 | 24.53 | 3.55 | 30.29 | 4.94 × |


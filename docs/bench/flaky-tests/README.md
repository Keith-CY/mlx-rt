# Two flaky tests, before and after the fix

`adaptive_speculation_asks_where_proposals_pay` (crates/mlx-rt/tests/speculative.rs) and the
serve tests (examples/serve/tests/serve.rs), run again and again on an Apple M3 Ultra (256 GB,
28 CPU cores), macOS 26.4.1, Rust 1.97.1, debug test binaries as `cargo test` builds them.

- Before: main at e7726fc. After: the fix (953acd9). The commits after it change only the bound
  of one assertion (the counters are the same) and these records.
- For the counters, the adaptive test had one more line that prints them (`STATS ...`), in both
  builds; it is not committed.
- The adaptive test alone (`--exact`). The serve tests as the whole test binary, with its
  default number of test threads (28 here), so that their servers start at the same time.
- The runs marked `-load` had a program that keeps 56 threads busy (twice the cores) running
  beside them; `loadavg.txt` has the load averages.

| | runs | failed | the counters the adaptive test checks |
|---|---:|---:|---|
| adaptive test, before | 50 | 0 | 26 different sets over the 4 cases; proposed 202–204, 37–41, 185–194, 28–32 |
| adaptive test, after | 50 | 0 | one set a case, the same in every run: proposed 204, 37, 193, 28 |
| adaptive test, before, with load | 10 | 0 | 17 different sets; proposed 203–204, 37–40, 182–194, 28–30 |
| adaptive test, after, with load | 20 | 0 | the same as without load |

The four cases, in order: attention and a settled state, each with proposals that are all
accepted and proposals that never are. A run of the adaptive test took 11.1 s before (it slept
the steps' times) and 0.4 s after.

| | runs | failed runs | port in use | server ended before it listened | Metal compilation | other |
|---|---:|---:|---:|---:|---:|---:|
| serve tests, before | 30 | 6 | 4 | 4 | 0 | 0 |
| serve tests, after | 30 | 0 | 0 | 0 | 0 | 0 |
| serve tests, before, with load | 20 | 2 | 2 | 0 | 0 | 0 |
| serve tests, after, with load | 20 | 0 | 0 | 0 | 0 | 0 |

Counted by runs; a run can have both. Port in use: the server printed `Address already in use
(os error 48)` and its test failed with `the server did not start` after 60 s (one test a run,
two in one of the runs with load), the API key test among them. Server ended before it
listened: the SIGTERM test, which reads the server's standard error itself, so the server's
reason is not in the log; it picked its port the same way. Metal compilation (`Unable to load
kernel ... Compilation failed`) is seen on the hosted runners' virtual GPU, not here, and is not
changed by the fix.

Files:

- `<name>.txt`: a line a run (run, pass or FAIL, seconds), then the totals.
- `<name>-counters.txt`: the adaptive test's counters, a line a run and case.
- `<name>-failures.txt`: the serve tests' failures, a line each with the run: the server's error,
  the test, the panic and its message.
- `probe-race.txt`, `probe_race.rs`: the race without a server. Threads that each pick a free
  port, give it up and start a child (`/bin/sleep`): with 16 threads 286 of 32000 ports were held
  by another thread's child, with 8 threads 9 of 16000, with 3 threads none of 12000 alone and 2 of
  6000 beside the busy threads; with a lock around making sockets and starting children, none of
  32000.
- `loadavg.txt`.

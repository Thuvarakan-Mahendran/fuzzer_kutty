# small_seeds – one minimal valid input per target

Used by `scripts/run_maml_experiment.py --seed-set small` (default on the
phase1-signal-fixes branch) for the gate, meta-training and evaluation runs.

| Target | Seed | Meaning |
|---|---|---|
| modbus | `01 03 00 00 00 01 84 0A` | unit 1, FC03 read one holding register (valid CRC) |
| uart   | `41 42 43 44 45 46 47 48` | eight plain data bytes; no idle/poll/burst events |
| cmux   | `F9 03 3F 01 1C F9`       | SABM on DLCI 0, the 27.010 connect frame (valid FCS) |

Why not `min_seeds/` (all-zero inputs of 2-4 bytes, used in Experiment 2)?
With coverage restricted to the target code, a zero seed is first trimmed to
four bytes and a run then only progresses if it happens to build a longer
valid frame early. In the phase 1 check, 3 of 4 Modbus runs with the dense
reward stayed at 26 queue entries of 4-5 bytes for the whole run. In
Experiment 2, log messages and libc paths that varied with the input length
provided the stepping stones. Why not the full corpora? They already reach
almost all reachable code, leaving nothing to learn.

Each seed reaches the parser and one handler; other function codes, events
and frame types are one or a few mutations away.

## Upstream-parser targets (zshim)

| Target | Seed | Bytes |
|---|---|---|
| http | `GET /a?b=1 HTTP/1.1` with one Host header | 34 |
| json | config object with a device, an interval and one sensor | 64 |
| coap | one CON GET /sensors/temp | 19 |
| dns | reply to an A query for www.example.com with one address | 50 |

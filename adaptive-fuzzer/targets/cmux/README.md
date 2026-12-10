# Zephyr modem CMUX target (held-out generalisation target)

Standalone copy of the Zephyr **v3.7.0** modem CMUX module (3GPP TS 27.010),
used as the held-out target for the meta-learning (first-order MAML)
experiments. The meta-training tasks are `modbus` and `uart` on ARM and RISC-V.
CMUX is never used in meta-training.

| File | Origin |
|---|---|
| `modem_cmux.c` | `subsys/modem/modem_cmux.c` @ v3.7.0, Mods M.1–M.3 (see file header) |
| `modem_pipe.c` | `subsys/modem/modem_pipe.c` @ v3.7.0, include line only |
| `include/modem_cmux.h` | verbatim `include/zephyr/modem/pipe.h` + `cmux.h` @ v3.7.0 |
| `include/zephyr_compat.h`, `zephyr_compat.c` | deterministic mock kernel (work queue + mock clock, events, ring buffer, slist, crc8) |
| `harness_cmux.c` | AFL++ harness: mock UART bus pipe, DLCI 1 and 2, control-flag scenarios |

## Input format

```
byte 0    control flags   0x01 connect   0x02 open DLCI1   0x04 open DLCI2
                          0x08 app TX    0x10 fire T1 timers 0x20 disconnect
                          0x40 app RX    0x80 close DLCI1
byte 1    RX chunk size (byte % 65, 0 = whole stream)
byte 2..  bytes received from the modem (max 1024)
```

Seeds: `python3 scripts/gen_cmux_seeds.py`, written to `corpus/cmux_seeds/` (valid FCS).

## Build variants (`CMUX_FLAGS`)

| `CMUX_FLAGS` | Behaviour |
|---|---|
| *(default)* `-DCMUX_PATCH_FCS_DATA_PTR=1` | NULL `frame.data` read fixed (as upstream `main`), FCS mismatch tolerated. Used for all campaigns and committed as `build/{arm,riscv}/fuzzer_cmux_*` |
| empty (`CMUX_FLAGS=`) | original v3.7.0 behaviour, NULL `frame.data` fault present |
| add `-DCMUX_FCS_BYPASS=0` | enforce FCS exactly as the real module |

```
make native_cmux native_cmux_noasan arm_cmux riscv_cmux     # campaign builds
make arm_cmux CMUX_FLAGS=                                    # original fault, for checks
```

Why the fix is the default: the original fault is hit within seconds by any
first non-UIH frame with data, so almost every crash and much of the execution
time of a campaign goes to that one trivial fault.

Changing `CMUX_FLAGS` forces a rebuild (`build/.cmux_flags` stamp).

## Known ground-truth fault (v3.7.0)

For a non-UIH frame, `modem_cmux_process_received_byte()` computes the FCS over
`cmux->frame.data`. That pointer is only assigned when a frame completes. After
`modem_cmux_init()` it is NULL, so the first frame, if it is non-UIH and carries
data, reads address 0. Reproducer:

```
printf '\x00\x00\xF9\x03\x3F\x03\x41\x00\xF9' > null_fcs.bin
```

Upstream `main` assigns `frame.data` before the FCS computation.

## Running campaigns

```
./scripts/run_campaign.sh --target cmux --arch arm   --mode stock_afl --duration 900
./scripts/run_all_embedded.sh --targets "cmux"
```

Native ASan builds of all embedded targets crash at random at start-up on this
host (about 25% of runs, no ASan report; none with ASLR off). This is the
clang-14 ASan / kernel 6.8 `mmap_rnd_bits` issue, and it is not specific to
CMUX. The QEMU (arm/riscv) binaries are not affected.

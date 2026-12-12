# zshim: shared host stand-ins for Zephyr headers

The `http`, `json`, `coap` and `dns` targets compile **unmodified** Zephyr
v3.7.0 library sources against these headers instead of a Zephyr build.

| Header | Behaviour |
|---|---|
| `zshim.h` (toolchain, util, byteorder, math_extras, atomic) | the macros/inlines the parsers use |
| logging, `printk` | compiled out (as `LOG_*` in the Modbus/UART/CMUX compat layers) |
| `__ASSERT`, `__ASSERT_NO_MSG` | abort, i.e. a `CONFIG_ASSERT=y` build: upstream asserts are invariants, so a failing one is a finding |
| `random/random.h` | deterministic generator, so executions are reproducible |
| `net/net_ip.h` | Zephyr's own address types (`struct sockaddr` sized for IPv6, as in Zephyr), not the POSIX ones |
| `net/buf.h` | flat buffer with Zephyr's tailroom assertion on every add |
| `net/net_mgmt.h` | events dropped |
| `sys/slist.h` | the singly linked list subset in use |

Per-target Kconfig values live in `targets/<name>/zshim_target_config.h`
(picked up automatically by `zshim.h`).

Build: `make zshim_targets` (ARM + RISC-V, with `.coderange` files), or
`make arm_<name>` / `riscv_<name>` / `native_<name>`.

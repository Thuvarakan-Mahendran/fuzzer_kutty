# Zephyr CoAP library target

| File | Origin |
|---|---|
| `coap.c`, `coap_link_format.c` | `subsys/net/lib/coap/` @ v3.7.0, unmodified |
| `include/zephyr/net/coap*.h` | `include/zephyr/net/` @ v3.7.0, unmodified |
| `zshim_target_config.h` | Kconfig defaults from `subsys/net/lib/coap/Kconfig` |
| `harness_coap.c` | AFL++ harness (see its header) |

Input: `flags (1) | up to 8 x [len (1) | datagram]`. Server role: requests are
dispatched with `coap_handle_request()` to plain, block-wise (Block1/Block2),
Observe, wildcard and `.well-known/core` resources; every built response must
parse again. Client role: replies are matched with `coap_response_received()`
and `coap_pending_received()`. Seed: `corpus/small_seeds/coap/get_sensors_temp.bin`.

Findings while building:
- `CONFIG_COAP_WELL_KNOWN_BLOCK_WISE=y` does not compile in v3.7.0
  (`coap_well_known_core_get_len()` definition and header disagree on `const`),
  so it stays at its default (n).
- UBSan reports a left shift of a negative value in `coap.c` (lines 1425/1455,
  option delta encoding); harmless on the targets used, not instrumented in
  campaign builds.

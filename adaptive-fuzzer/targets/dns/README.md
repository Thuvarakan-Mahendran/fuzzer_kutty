# Zephyr DNS message codec target

| File | Origin |
|---|---|
| `dns_pack.c`, `dns_pack.h`, `dns_internal.h` | `subsys/net/lib/dns/` @ v3.7.0, unmodified |
| `include/zephyr/net/dns_resolve.h` | stub: `dns_pack.c` uses nothing from it |
| `zshim_target_config.h` | `CONFIG_MDNS_RESOLVER=y` |
| `harness_dns.c` | AFL++ harness (see its header) |

Input: `flags (1) | DNS message (<= 1024)`. Resolver path: the reply is checked
as `dns_validate_msg()` in `resolve.c` does (answer loop, CNAME chasing,
`dns_copy_qname()`, re-query with `dns_msg_pack_query()`). Responder path: an
mDNS/LLMNR query unpacked as `mdns_responder.c` does. Seed:
`corpus/small_seeds/dns/a_reply.bin`.

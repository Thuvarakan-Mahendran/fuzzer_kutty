# Zephyr HTTP/1.x parser target

| File | Origin |
|---|---|
| `http_parser.c`, `http_parser_url.c` | `subsys/net/lib/http/` @ v3.7.0, unmodified |
| `include/zephyr/net/http/*.h` | `include/zephyr/net/http/` @ v3.7.0, unmodified |
| `harness_http.c` | AFL++ harness (see its header) |

Input: `flags (1) | chunk size (1) | stream (<= 2048)`. The stream is fed to
`http_parser_execute()` in chunks; every URL also goes through
`http_parser_parse_url()`. Seed: `corpus/small_seeds/http/get_request.bin`.

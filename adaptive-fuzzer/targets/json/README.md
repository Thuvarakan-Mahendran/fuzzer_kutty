# Zephyr JSON library target

| File | Origin |
|---|---|
| `json.c` | `lib/utils/json.c` @ v3.7.0, unmodified |
| `include/zephyr/data/json.h` | `include/zephyr/data/json.h` @ v3.7.0, unmodified |
| `harness_json.c` | AFL++ harness (see its header) |

Input: `mode (1) | JSON text (<= 1024)`; modes: object decode + re-encode,
array decode + re-encode, streamed array (`json_arr_separate_parse_object`),
`json_escape`. Re-encoding checks `json_calc_encoded_len()` against what the
encoder writes. Note: `JSON_TOK_OPAQUE` accepts only a string value (library
behaviour). Seed: `corpus/small_seeds/json/config_object.bin`.

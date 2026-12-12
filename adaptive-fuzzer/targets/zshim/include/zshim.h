/*
 * zshim.h - minimal host-side stand-ins for the Zephyr kernel/library headers
 * that the upstream v3.7.0 parsers below include (targets/http, json, coap, dns).
 * The parser sources themselves are copied unmodified; only these headers differ.
 *
 *   logging       compiled out (as LOG_* in the Modbus/UART/CMUX compat layers)
 *   __ASSERT      aborts, i.e. a CONFIG_ASSERT=y build: upstream asserts are
 *                 real invariants, so a failing one is a genuine finding
 *   random        deterministic, so every execution is reproducible
 */
#ifndef ZSHIM_H
#define ZSHIM_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/types.h>

/* Per-target Kconfig values (targets/<name>/zshim_target_config.h) */
#if __has_include("zshim_target_config.h")
#include "zshim_target_config.h"
#endif

/* ---- toolchain ---- */
#ifndef __fallthrough
#define __fallthrough __attribute__((fallthrough))
#endif
#define __packed        __attribute__((__packed__))
#define __aligned(x)    __attribute__((__aligned__(x)))
#define __unused        __attribute__((__unused__))
#define __maybe_unused  __attribute__((__unused__))
#define __printf_like(f, a) __attribute__((format(printf, f, a)))
#define ALWAYS_INLINE   inline __attribute__((always_inline))
#define likely(x)       __builtin_expect((bool)!!(x), true)
#define unlikely(x)     __builtin_expect((bool)!!(x), false)
#define BUILD_ASSERT(cond, ...) _Static_assert(cond, "" __VA_ARGS__)
#define __deprecated
#define __syscall
#define FUNC_NORETURN   __attribute__((__noreturn__))
#define CODE_UNREACHABLE __builtin_unreachable()

/* ---- assert (CONFIG_ASSERT=y) ---- */
#define __ASSERT(cond, fmt, ...)                                               \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "ASSERTION FAIL [%s] @ %s:%d\n", #cond, __FILE__,  \
                    __LINE__);                                                 \
            abort();                                                           \
        }                                                                      \
    } while (0)
#define __ASSERT_NO_MSG(cond) __ASSERT(cond, "")
#define __ASSERT_EVAL(expr1, expr2, test, fmt, ...) do { expr2; __ASSERT(test, fmt); } while (0)

/* ---- util ---- */
#ifndef ARRAY_SIZE
#define ARRAY_SIZE(a)   (sizeof(a) / sizeof((a)[0]))
#endif
#ifndef MIN
#define MIN(a, b)       (((a) < (b)) ? (a) : (b))
#endif
#ifndef MAX
#define MAX(a, b)       (((a) > (b)) ? (a) : (b))
#endif
#define CLAMP(v, lo, hi) MIN(MAX(v, lo), hi)
#define BIT(n)          (1UL << (n))
#define BIT_MASK(n)     (BIT(n) - 1UL)
#define ROUND_UP(x, a)  ((((unsigned long)(x) + ((unsigned long)(a) - 1)) / (unsigned long)(a)) * (unsigned long)(a))
#define DIV_ROUND_UP(n, d) (((n) + (d) - 1) / (d))
#define IN_RANGE(v, lo, hi) ((v) >= (lo) && (v) <= (hi))
#define CONTAINER_OF(ptr, type, field) ((type *)(((char *)(ptr)) - offsetof(type, field)))
#define POINTER_TO_UINT(x) ((uintptr_t)(x))
#define UINT_TO_POINTER(x) ((void *)(uintptr_t)(x))
#define POINTER_TO_INT(x)  ((intptr_t)(x))
#define INT_TO_POINTER(x)  ((void *)(intptr_t)(x))
#define STRINGIFY(s)    Z_STRINGIFY(s)
#define Z_STRINGIFY(s)  #s
#define FIELD_GET(m, v) (((v) & (m)) / ((m) & ~((m) << 1)))
#define IS_ENABLED(config_macro) Z_IS_ENABLED1(config_macro)
#define Z_IS_ENABLED1(config_macro) Z_IS_ENABLED2(_XXXX##config_macro)
#define _XXXX1 _YYYY,
#define Z_IS_ENABLED2(one_or_two_args) Z_IS_ENABLED3(one_or_two_args 1, 0)
#define Z_IS_ENABLED3(ignore_this, val, ...) val
#define COND_CODE_1(flag, if_1, else_code) Z_COND1(_XXXX##flag, if_1, else_code)
#define Z_COND1(f, a, b) Z_COND2(f, a, b)
#define Z_COND2(one_or_two_args, a, b) Z_COND3(one_or_two_args Z_UNPACK a, Z_UNPACK b)
#define Z_COND3(ignore, val, ...) val
#define Z_UNPACK(...) __VA_ARGS__
#define IF_ENABLED(flag, code) COND_CODE_1(flag, code, ())
#define IF_DISABLED(flag, code) COND_CODE_1(flag, (), code)

#define ARG_UNUSED(x)   (void)(x)
#define ZERO_OR_COMPILE_ERROR(cond) ((int)sizeof(char[1 - 2 * !(cond)]) - 1)

/* ---- printk / logging (compiled out) ---- */
#define snprintk        snprintf
#define vsnprintk       vsnprintf
#define printk(...)     do { if (0) printf(__VA_ARGS__); } while (0)
#define LOG_MODULE_REGISTER(...)
#define LOG_MODULE_DECLARE(...)
#define LOG_ERR(...)    do { if (0) printf(__VA_ARGS__); } while (0)
#define LOG_WRN(...)    do { if (0) printf(__VA_ARGS__); } while (0)
#define LOG_INF(...)    do { if (0) printf(__VA_ARGS__); } while (0)
#define LOG_DBG(...)    do { if (0) printf(__VA_ARGS__); } while (0)
#define LOG_HEXDUMP_ERR(d, l, s) do { (void)(d); (void)(l); } while (0)
#define LOG_HEXDUMP_WRN(d, l, s) do { (void)(d); (void)(l); } while (0)
#define LOG_HEXDUMP_INF(d, l, s) do { (void)(d); (void)(l); } while (0)
#define LOG_HEXDUMP_DBG(d, l, s) do { (void)(d); (void)(l); } while (0)
#define NET_DBG(...)    LOG_DBG(__VA_ARGS__)
#define NET_ERR(...)    LOG_ERR(__VA_ARGS__)
#define NET_WARN(...)   LOG_WRN(__VA_ARGS__)
#define NET_INFO(...)   LOG_INF(__VA_ARGS__)
#define NET_HEXDUMP_DBG(d, l, s) LOG_HEXDUMP_DBG(d, l, s)

/* ---- byte order ---- */
static inline uint16_t sys_get_be16(const uint8_t s[2]) { return (uint16_t)((s[0] << 8) | s[1]); }
static inline uint32_t sys_get_be32(const uint8_t s[4]) { return ((uint32_t)sys_get_be16(s) << 16) | sys_get_be16(&s[2]); }
static inline uint16_t sys_get_le16(const uint8_t s[2]) { return (uint16_t)((s[1] << 8) | s[0]); }
static inline uint32_t sys_get_le32(const uint8_t s[4]) { return ((uint32_t)sys_get_le16(&s[2]) << 16) | sys_get_le16(s); }
static inline void sys_put_be16(uint16_t v, uint8_t d[2]) { d[0] = (uint8_t)(v >> 8); d[1] = (uint8_t)v; }
static inline void sys_put_be32(uint32_t v, uint8_t d[4]) { sys_put_be16((uint16_t)(v >> 16), d); sys_put_be16((uint16_t)v, &d[2]); }
static inline void sys_put_le16(uint16_t v, uint8_t d[2]) { d[0] = (uint8_t)v; d[1] = (uint8_t)(v >> 8); }
static inline void sys_put_le32(uint32_t v, uint8_t d[4]) { sys_put_le16((uint16_t)v, d); sys_put_le16((uint16_t)(v >> 16), &d[2]); }
#define sys_be16_to_cpu(x) __builtin_bswap16((uint16_t)(x))
#define sys_cpu_to_be16(x) __builtin_bswap16((uint16_t)(x))
#define sys_be32_to_cpu(x) __builtin_bswap32((uint32_t)(x))
#define sys_cpu_to_be32(x) __builtin_bswap32((uint32_t)(x))
#define sys_le16_to_cpu(x) ((uint16_t)(x))
#define sys_cpu_to_le16(x) ((uint16_t)(x))

#define UNALIGNED_GET(p) __extension__ ({ __typeof__(*(p)) _v; memcpy(&_v, (p), sizeof(_v)); _v; })
#define UNALIGNED_PUT(v, p) do { __typeof__(*(p)) _v = (v); memcpy((p), &_v, sizeof(_v)); } while (0)

/* ---- math_extras ---- */
static inline int u32_count_trailing_zeros(uint32_t x) { return x ? __builtin_ctz(x) : 32; }
static inline int u32_count_leading_zeros(uint32_t x) { return x ? __builtin_clz(x) : 32; }
#define u16_add_overflow(a, b, r) __builtin_add_overflow(a, b, r)
#define u32_add_overflow(a, b, r) __builtin_add_overflow(a, b, r)
#define u32_mul_overflow(a, b, r) __builtin_mul_overflow(a, b, r)
#define size_add_overflow(a, b, r) __builtin_add_overflow(a, b, r)
#define size_mul_overflow(a, b, r) __builtin_mul_overflow(a, b, r)

/* ---- random (deterministic) ---- */
static inline uint32_t sys_rand32_get(void) { static uint32_t s = 0x12345678u; s = s * 1103515245u + 12345u; return s; }
static inline void sys_rand_get(void *dst, size_t len) { uint8_t *p = (uint8_t *)dst; while (len--) *p++ = (uint8_t)sys_rand32_get(); }
static inline uint16_t sys_rand16_get(void) { return (uint16_t)sys_rand32_get(); }

/* ---- atomic (single-threaded) ---- */
typedef long atomic_t;
typedef atomic_t atomic_val_t;
static inline atomic_val_t atomic_inc(atomic_t *t) { return (*t)++; }
static inline atomic_val_t atomic_get(const atomic_t *t) { return *t; }
static inline atomic_val_t atomic_set(atomic_t *t, atomic_val_t v) { atomic_val_t o = *t; *t = v; return o; }
#define ATOMIC_INIT(i) (i)

/* ---- time ---- */
static inline int64_t k_uptime_get(void) { return 0; }
static inline uint32_t k_uptime_get_32(void) { return 0; }
#define MSEC_PER_SEC 1000U
#endif

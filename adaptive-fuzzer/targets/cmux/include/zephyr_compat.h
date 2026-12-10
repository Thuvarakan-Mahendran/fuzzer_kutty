/*
 * zephyr_compat.h – Host-side compatibility shim for the Zephyr modem CMUX target
 *
 * Provides every kernel / library symbol used by the standalone copies of
 *   zephyr v3.7.0  subsys/modem/modem_cmux.c
 *   zephyr v3.7.0  subsys/modem/modem_pipe.c
 * so they compile without the Zephyr build system, natively (afl-clang-fast)
 * and for ARM32 / RISC-V64 Linux user mode (QEMU).
 *
 * Kernel services are replaced by deterministic single-threaded equivalents:
 *   - k_work_delayable  -> cooperative mock work queue driven by the harness
 *                          (cmux_mock_workq_drain), with a mock millisecond clock
 *                          so the CMUX T1 retransmission timers can be fired
 *                          deterministically (cmux_mock_time_advance).
 *   - k_event           -> plain bit mask; k_event_wait() never blocks and
 *                          returns the currently posted bits.
 *   - k_mutex/k_spinlock-> no-ops (single thread).
 *   - ring_buf          -> byte ring buffer with the claim/finish API subset.
 *   - sys_slist         -> minimal singly linked list.
 *   - crc8()            -> same bitwise algorithm as zephyr lib/crc/crc8_sw.c.
 *
 * FUZZING ONLY – do not ship in production firmware.
 */

#ifndef ZEPHYR_COMPAT_CMUX_H
#define ZEPHYR_COMPAT_CMUX_H

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* =========================================================================
 * Kconfig values used by the upstream sources
 * ========================================================================= */

#define CONFIG_MODEM_CMUX_LOG_LEVEL          0
#define CONFIG_MODEM_STATS                   0
#ifndef CONFIG_MODEM_CMUX_WORK_BUFFER_SIZE
#  define CONFIG_MODEM_CMUX_WORK_BUFFER_SIZE 64   /* Zephyr Kconfig default */
#endif

/* =========================================================================
 * Logging – silent by default (stderr I/O per frame would dominate exec time).
 * Build with -DCMUX_LOG_VERBOSE=1 to print warnings/errors for triage.
 * The if (0) form keeps format/argument type checking without evaluating.
 * ========================================================================= */

#define LOG_MODULE_REGISTER(name, level)  /* no-op */
#define LOG_MODULE_DECLARE(name, level)   /* no-op */

#if defined(CMUX_LOG_VERBOSE) && CMUX_LOG_VERBOSE
#  define LOG_ERR(fmt, ...) fprintf(stderr, "[CMUX_ERR] " fmt "\n", ##__VA_ARGS__)
#  define LOG_WRN(fmt, ...) fprintf(stderr, "[CMUX_WRN] " fmt "\n", ##__VA_ARGS__)
#else
#  define LOG_ERR(fmt, ...) do { if (0) fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)
#  define LOG_WRN(fmt, ...) do { if (0) fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)
#endif
#define LOG_INF(fmt, ...) do { if (0) fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)
#define LOG_DBG(fmt, ...) do { if (0) fprintf(stderr, fmt, ##__VA_ARGS__); } while (0)
#define LOG_HEXDUMP_DBG(data, len, str) do { (void)(data); (void)(len); (void)(str); } while (0)

/* =========================================================================
 * Assertions – NDEBUG-immune, abort() so AFL++ records SIGABRT (as UART/Modbus)
 * ========================================================================= */

#define __ASSERT_NO_MSG(cond)                                                 \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[CMUX_ASSERT] %s:%d: %s\n",                      \
                    __FILE__, __LINE__, #cond);                               \
            abort();                                                          \
        }                                                                     \
    } while (0)

#define __ASSERT(cond, fmt, ...)                                              \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[CMUX_ASSERT] %s:%d: " fmt "\n",                 \
                    __FILE__, __LINE__, ##__VA_ARGS__);                       \
            abort();                                                          \
        }                                                                     \
    } while (0)

/* =========================================================================
 * Utility macros
 * ========================================================================= */

#ifndef MIN
#  define MIN(a, b)  ((a) < (b) ? (a) : (b))
#endif
#ifndef BIT
#  define BIT(n)  (1UL << (n))
#endif
#define ARRAY_SIZE(arr)  (sizeof(arr) / sizeof((arr)[0]))
#define CONTAINER_OF(ptr, type, field) \
    ((type *)((char *)(ptr) - offsetof(type, field)))
#define __fallthrough  __attribute__((fallthrough))

/* =========================================================================
 * Timeouts (milliseconds on the mock clock)
 * ========================================================================= */

typedef int64_t k_timeout_t;
#define K_NO_WAIT    ((k_timeout_t)0)
#define K_FOREVER    ((k_timeout_t)-1)
#define K_MSEC(ms)   ((k_timeout_t)(ms))

/* =========================================================================
 * Mutex / spinlock – single-threaded no-ops
 * K_SPINLOCK(lock) { ... K_SPINLOCK_BREAK; ... } runs its body exactly once;
 * K_SPINLOCK_BREAK leaves the body early, as in Zephyr (where it is `continue`).
 * ========================================================================= */

struct k_mutex    { int locked; };
struct k_spinlock { int locked; };

static inline int k_mutex_init(struct k_mutex *m) { m->locked = 0; return 0; }
static inline int k_mutex_lock(struct k_mutex *m, k_timeout_t t) { (void)t; m->locked++; return 0; }
static inline int k_mutex_unlock(struct k_mutex *m) { m->locked--; return 0; }

#define K_SPINLOCK(lck) \
    for (int _k_spin_once = ((void)(lck), 1); _k_spin_once; _k_spin_once = 0)
#define K_SPINLOCK_BREAK  continue

/* =========================================================================
 * k_event – non-blocking bit mask
 * ========================================================================= */

struct k_event { uint32_t events; };

static inline void     k_event_init(struct k_event *e)                { e->events = 0; }
static inline uint32_t k_event_post(struct k_event *e, uint32_t ev)   { uint32_t o = e->events; e->events |= ev; return o; }
static inline uint32_t k_event_set(struct k_event *e, uint32_t ev)    { uint32_t o = e->events; e->events = ev; return o; }
static inline uint32_t k_event_clear(struct k_event *e, uint32_t ev)  { uint32_t o = e->events; e->events &= ~ev; return o; }
static inline uint32_t k_event_test(struct k_event *e, uint32_t mask) { return e->events & mask; }
static inline uint32_t k_event_wait(struct k_event *e, uint32_t mask, bool reset, k_timeout_t t)
{
    (void)t;
    if (reset)
        e->events = 0;
    return e->events & mask;   /* single thread: nothing can post while we "wait" */
}

/* =========================================================================
 * Delayable work – cooperative mock work queue
 * ========================================================================= */

struct k_work;
typedef void (*k_work_handler_t)(struct k_work *work);

struct k_work      { k_work_handler_t handler; };
struct k_work_sync { int unused; };

struct k_work_delayable {
    struct k_work work;
    bool          pending;
    int64_t       due_ms;
};

void k_work_init_delayable(struct k_work_delayable *dwork, k_work_handler_t handler);
int  k_work_schedule(struct k_work_delayable *dwork, k_timeout_t delay);
int  k_work_cancel_delayable(struct k_work_delayable *dwork);
bool k_work_cancel_delayable_sync(struct k_work_delayable *dwork, struct k_work_sync *sync);

static inline bool k_work_delayable_is_pending(const struct k_work_delayable *dwork)
{
    return dwork->pending;
}

static inline struct k_work_delayable *k_work_delayable_from_work(struct k_work *work)
{
    return CONTAINER_OF(work, struct k_work_delayable, work);
}

/* Harness-side control of the mock kernel */
void     cmux_mock_kernel_reset(void);
size_t   cmux_mock_workq_drain(size_t max_items);
void     cmux_mock_time_advance(int64_t ms);
uint64_t cmux_mock_workq_overruns(void);

/* =========================================================================
 * Ring buffer (subset of <zephyr/sys/ring_buffer.h> used by CMUX)
 * ========================================================================= */

struct ring_buf {
    uint8_t  *buffer;
    uint32_t  size;
    uint32_t  head;        /* read index  */
    uint32_t  count;       /* bytes stored */
    uint32_t  claimed;     /* bytes handed out by the last get_claim */
};

void     ring_buf_init(struct ring_buf *rb, uint32_t size, uint8_t *data);
void     ring_buf_reset(struct ring_buf *rb);
uint32_t ring_buf_put(struct ring_buf *rb, const uint8_t *data, uint32_t size);
uint32_t ring_buf_get(struct ring_buf *rb, uint8_t *data, uint32_t size);
uint32_t ring_buf_get_claim(struct ring_buf *rb, uint8_t **data, uint32_t size);
int      ring_buf_get_finish(struct ring_buf *rb, uint32_t size);

static inline uint32_t ring_buf_capacity_get(const struct ring_buf *rb) { return rb->size; }
static inline uint32_t ring_buf_size_get(const struct ring_buf *rb)     { return rb->count; }
static inline uint32_t ring_buf_space_get(const struct ring_buf *rb)    { return rb->size - rb->count; }
static inline bool     ring_buf_is_empty(const struct ring_buf *rb)     { return rb->count == 0; }

/* =========================================================================
 * Singly linked list (subset of <zephyr/sys/slist.h>)
 * ========================================================================= */

typedef struct _snode { struct _snode *next; } sys_snode_t;
typedef struct _slist { sys_snode_t *head; sys_snode_t *tail; } sys_slist_t;

static inline void sys_slist_init(sys_slist_t *list) { list->head = NULL; list->tail = NULL; }

static inline void sys_slist_append(sys_slist_t *list, sys_snode_t *node)
{
    node->next = NULL;
    if (list->tail == NULL) {
        list->head = node;
        list->tail = node;
    } else {
        list->tail->next = node;
        list->tail = node;
    }
}

#define SYS_SLIST_FOR_EACH_NODE(list, sn) \
    for ((sn) = (list)->head; (sn) != NULL; (sn) = (sn)->next)

/* =========================================================================
 * CRC-8 (zephyr lib/crc/crc8_sw.c algorithm)
 * ========================================================================= */

uint8_t crc8(const uint8_t *src, size_t len, uint8_t polynomial,
             uint8_t initial_value, bool reversed);

#endif /* ZEPHYR_COMPAT_CMUX_H */

/*
 * zephyr_compat.c – Mock kernel services for the standalone CMUX target.
 *
 * See include/zephyr_compat.h for the rationale of each replacement.
 * FUZZING ONLY.
 */

#include "include/zephyr_compat.h"

/* =========================================================================
 * Mock clock + cooperative work queue
 * ========================================================================= */

#define CMUX_MOCK_MAX_WORK  32U

static struct k_work_delayable *g_work_items[CMUX_MOCK_MAX_WORK];
static size_t   g_work_count;
static int64_t  g_now_ms;
static uint64_t g_workq_overruns;

void cmux_mock_kernel_reset(void)
{
    memset(g_work_items, 0, sizeof(g_work_items));
    g_work_count = 0;
    g_now_ms = 0;
}

void k_work_init_delayable(struct k_work_delayable *dwork, k_work_handler_t handler)
{
    __ASSERT_NO_MSG(dwork != NULL);
    dwork->work.handler = handler;
    dwork->pending = false;
    dwork->due_ms = 0;

    for (size_t i = 0; i < g_work_count; i++) {
        if (g_work_items[i] == dwork)
            return;                       /* re-initialised: already registered */
    }
    __ASSERT_NO_MSG(g_work_count < CMUX_MOCK_MAX_WORK);
    g_work_items[g_work_count++] = dwork;
}

int k_work_schedule(struct k_work_delayable *dwork, k_timeout_t delay)
{
    /* Zephyr semantics: no effect if the item is already scheduled. */
    if (dwork->pending)
        return 0;
    dwork->pending = true;
    dwork->due_ms = g_now_ms + ((delay > 0) ? delay : 0);
    return 1;
}

int k_work_cancel_delayable(struct k_work_delayable *dwork)
{
    dwork->pending = false;
    return 0;
}

bool k_work_cancel_delayable_sync(struct k_work_delayable *dwork, struct k_work_sync *sync)
{
    (void)sync;
    bool was_pending = dwork->pending;
    dwork->pending = false;
    return was_pending;
}

/*
 * Run due work items (earliest deadline first, registration order on ties)
 * until none is due or max_items have run. A bounded budget turns a work
 * item that reschedules itself forever into a counted overrun instead of a hang.
 */
size_t cmux_mock_workq_drain(size_t max_items)
{
    size_t ran = 0;

    while (ran < max_items) {
        struct k_work_delayable *next = NULL;

        for (size_t i = 0; i < g_work_count; i++) {
            struct k_work_delayable *w = g_work_items[i];
            if (w->pending && w->due_ms <= g_now_ms &&
                (next == NULL || w->due_ms < next->due_ms))
                next = w;
        }
        if (next == NULL)
            return ran;

        next->pending = false;
        if (next->work.handler != NULL)
            next->work.handler(&next->work);
        ran++;
    }

    g_workq_overruns++;
    return ran;
}

void cmux_mock_time_advance(int64_t ms)
{
    if (ms > 0)
        g_now_ms += ms;
}

uint64_t cmux_mock_workq_overruns(void)
{
    return g_workq_overruns;
}

/* =========================================================================
 * Ring buffer
 * ========================================================================= */

void ring_buf_init(struct ring_buf *rb, uint32_t size, uint8_t *data)
{
    rb->buffer = data;
    rb->size = size;
    ring_buf_reset(rb);
}

void ring_buf_reset(struct ring_buf *rb)
{
    rb->head = 0;
    rb->count = 0;
    rb->claimed = 0;
}

uint32_t ring_buf_put(struct ring_buf *rb, const uint8_t *data, uint32_t size)
{
    uint32_t n = MIN(size, ring_buf_space_get(rb));

    for (uint32_t i = 0; i < n; i++) {
        uint32_t idx = (rb->head + rb->count) % rb->size;
        rb->buffer[idx] = data[i];
        rb->count++;
    }
    return n;
}

uint32_t ring_buf_get(struct ring_buf *rb, uint8_t *data, uint32_t size)
{
    uint32_t n = MIN(size, rb->count);

    for (uint32_t i = 0; i < n; i++) {
        if (data != NULL)
            data[i] = rb->buffer[rb->head];
        rb->head = (rb->head + 1) % rb->size;
        rb->count--;
    }
    rb->claimed = 0;
    return n;
}

uint32_t ring_buf_get_claim(struct ring_buf *rb, uint8_t **data, uint32_t size)
{
    uint32_t contiguous = rb->size - rb->head;
    uint32_t n = MIN(MIN(size, rb->count), contiguous);

    *data = &rb->buffer[rb->head];
    rb->claimed = n;
    return n;
}

int ring_buf_get_finish(struct ring_buf *rb, uint32_t size)
{
    if (size > rb->claimed)
        return -EINVAL;
    rb->head = (rb->head + size) % rb->size;
    rb->count -= size;
    rb->claimed = 0;
    return 0;
}

/* =========================================================================
 * CRC-8 – bitwise algorithm of zephyr lib/crc/crc8_sw.c
 * ========================================================================= */

uint8_t crc8(const uint8_t *src, size_t len, uint8_t polynomial,
             uint8_t initial_value, bool reversed)
{
    uint8_t crc = initial_value;

    for (size_t i = 0; i < len; i++) {
        crc ^= src[i];
        for (size_t j = 0; j < 8; j++) {
            if (reversed) {
                if (crc & 0x01)
                    crc = (uint8_t)((crc >> 1) ^ polynomial);
                else
                    crc >>= 1;
            } else {
                if (crc & 0x80)
                    crc = (uint8_t)((crc << 1) ^ polynomial);
                else
                    crc <<= 1;
            }
        }
    }
    return crc;
}

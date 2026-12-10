/*
 * harness_cmux.c – AFL++ fuzzing harness for the Zephyr modem CMUX module
 *
 * Models a Zephyr device that multiplexes a cellular-modem UART with CMUX
 * (3GPP TS 27.010): the fuzz input is the byte stream arriving from the modem
 * on the UART ("bus pipe"); two DLCI channels (1 and 2) are configured, as an
 * application would for AT commands and PPP data.
 *
 * Input layout
 *   byte 0      control flags (host-side actions, see CTRL_*)
 *   byte 1      RX chunk size: bytes delivered per UART "receive ready"
 *               (byte % 65; 0 = whole stream at once)
 *   byte 2..N   bytes received from the modem on the bus pipe
 *
 * Per execution the harness re-initialises CMUX and both DLCIs, attaches the
 * mock bus pipe, applies the control actions, feeds the stream chunk by chunk
 * while running the mock work queue, then checks post-conditions.
 *
 * Supports AFL++ persistent mode (__AFL_LOOP) and file/stdin replay, like the
 * Modbus and UART harnesses. FUZZING ONLY.
 */

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "include/modem_cmux.h"

const char *__asan_default_options(void)
{
    return "detect_leaks=0";
}

/* ---------------------------------------------------------------- limits */

#define HARNESS_HDR_BYTES     2U
#define HARNESS_STREAM_MAX    1024U
#define HARNESS_BUF_SIZE      (HARNESS_HDR_BYTES + HARNESS_STREAM_MAX)
#define WORKQ_BUDGET          100000U   /* work items per drain before "livelock" */
#define T1_FIRE_MS            400       /* > MODEM_CMUX_T1_TIMEOUT (330 ms)        */

/* ---------------------------------------------------------- control bits */

#define CTRL_CONNECT      0x01U  /* host starts CMUX connect (SABM on DLCI 0)   */
#define CTRL_OPEN_DLCI1   0x02U  /* app opens DLCI 1 (SABM on DLCI 1)           */
#define CTRL_OPEN_DLCI2   0x04U  /* app opens DLCI 2                            */
#define CTRL_APP_TX       0x08U  /* app writes to DLCI 1 after every chunk      */
#define CTRL_TIMERS       0x10U  /* advance clock past T1 after every chunk     */
#define CTRL_DISCONNECT   0x20U  /* host disconnects (CLD) half-way through     */
#define CTRL_APP_RX       0x40U  /* app reads DLCI 1/2 after every chunk        */
#define CTRL_CLOSE_DLCI1  0x80U  /* app closes DLCI 1 half-way through          */

#define HARNESS_INVARIANT(cond)                                               \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "[CMUX_HARNESS_INVARIANT] %s:%d: %s\n",           \
                    __FILE__, __LINE__, #cond);                               \
            abort();                                                          \
        }                                                                     \
    } while (0)

/* ------------------------------------------------------------ instances */

static struct modem_cmux      g_cmux;
static uint8_t                g_cmux_rx_buf[128];
static uint8_t                g_cmux_tx_buf[256];

static struct modem_cmux_dlci g_dlci1, g_dlci2;
static uint8_t                g_dlci1_buf[128], g_dlci2_buf[128];
static struct modem_pipe     *g_dlci1_pipe, *g_dlci2_pipe;

/* ---------------------------------------------------- mock UART bus pipe */

struct bus_mock {
    const uint8_t *data;
    size_t         len;
    size_t         pos;
    size_t         avail;      /* bytes "arrived" so far */
    size_t         tx_bytes;
    uint8_t        tx_xor;     /* forces a read of every transmitted byte (ASan) */
};

static struct bus_mock   g_bus;
static struct modem_pipe g_bus_pipe;

static int bus_open(void *data)
{
    (void)data;
    modem_pipe_notify_opened(&g_bus_pipe);
    return 0;
}

static int bus_transmit(void *data, const uint8_t *buf, size_t size)
{
    struct bus_mock *b = data;
    for (size_t i = 0; i < size; i++)
        b->tx_xor ^= buf[i];
    b->tx_bytes += size;
    return (int)size;
}

static int bus_receive(void *data, uint8_t *buf, size_t size)
{
    struct bus_mock *b = data;
    size_t n = MIN(size, b->avail - b->pos);

    memcpy(buf, b->data + b->pos, n);
    b->pos += n;
    return (int)n;
}

static int bus_close(void *data)
{
    (void)data;
    modem_pipe_notify_closed(&g_bus_pipe);
    return 0;
}

static struct modem_pipe_api g_bus_api = {
    .open = bus_open,
    .transmit = bus_transmit,
    .receive = bus_receive,
    .close = bus_close,
};

/* -------------------------------------------------- application side */

static uint32_t g_app_events[4];

static void dlci_app_callback(struct modem_pipe *pipe, enum modem_pipe_event event,
                              void *user_data)
{
    (void)pipe;
    (void)user_data;
    if ((unsigned)event < ARRAY_SIZE(g_app_events))
        g_app_events[event]++;
}

static void app_read(struct modem_pipe *pipe)
{
    uint8_t buf[64];
    for (int i = 0; i < 8; i++) {
        if (modem_pipe_receive(pipe, buf, sizeof(buf)) <= 0)
            break;
    }
}

static void drain(void)
{
    uint64_t before = cmux_mock_workq_overruns();
    cmux_mock_workq_drain(WORKQ_BUDGET);
    /* A work item that reschedules itself forever is a livelock in the module. */
    HARNESS_INVARIANT(cmux_mock_workq_overruns() == before);
}

/* ------------------------------------------------------- setup / checks */

static void cmux_setup(void)
{
    const struct modem_cmux_config cfg = {
        .callback = NULL,
        .user_data = NULL,
        .receive_buf = g_cmux_rx_buf,
        .receive_buf_size = sizeof(g_cmux_rx_buf),
        .transmit_buf = g_cmux_tx_buf,
        .transmit_buf_size = sizeof(g_cmux_tx_buf),
    };
    const struct modem_cmux_dlci_config d1 = {
        .dlci_address = 1,
        .receive_buf = g_dlci1_buf,
        .receive_buf_size = sizeof(g_dlci1_buf),
    };
    const struct modem_cmux_dlci_config d2 = {
        .dlci_address = 2,
        .receive_buf = g_dlci2_buf,
        .receive_buf_size = sizeof(g_dlci2_buf),
    };

    cmux_mock_kernel_reset();
    memset(&g_bus, 0, sizeof(g_bus));
    memset(g_app_events, 0, sizeof(g_app_events));

    modem_cmux_init(&g_cmux, &cfg);
    g_dlci1_pipe = modem_cmux_dlci_init(&g_cmux, &g_dlci1, &d1);
    g_dlci2_pipe = modem_cmux_dlci_init(&g_cmux, &g_dlci2, &d2);
    modem_pipe_attach(g_dlci1_pipe, dlci_app_callback, NULL);
    modem_pipe_attach(g_dlci2_pipe, dlci_app_callback, NULL);

    modem_pipe_init(&g_bus_pipe, &g_bus, &g_bus_api);
    HARNESS_INVARIANT(modem_pipe_open(&g_bus_pipe) == 0);
    HARNESS_INVARIANT(modem_cmux_attach(&g_cmux, &g_bus_pipe) == 0);
    drain();
}

static void check_post_conditions(void)
{
    HARNESS_INVARIANT(g_cmux.frame_header_len <= sizeof(g_cmux.frame_header));
    HARNESS_INVARIANT(g_cmux.state <= MODEM_CMUX_STATE_DISCONNECTING);
    HARNESS_INVARIANT(g_cmux.receive_state <= MODEM_CMUX_RECEIVE_STATE_EOF);
    HARNESS_INVARIANT(ring_buf_size_get(&g_cmux.transmit_rb) <=
                      ring_buf_capacity_get(&g_cmux.transmit_rb));
    HARNESS_INVARIANT(ring_buf_size_get(&g_dlci1.receive_rb) <=
                      ring_buf_capacity_get(&g_dlci1.receive_rb));
    HARNESS_INVARIANT(ring_buf_size_get(&g_dlci2.receive_rb) <=
                      ring_buf_capacity_get(&g_dlci2.receive_rb));
    HARNESS_INVARIANT(g_dlci1.state <= MODEM_CMUX_DLCI_STATE_CLOSING);
    HARNESS_INVARIANT(g_dlci2.state <= MODEM_CMUX_DLCI_STATE_CLOSING);
    HARNESS_INVARIANT(g_bus.pos <= g_bus.len);
}

/* ------------------------------------------------------------ one input */

void fuzz_cmux_one_input(const uint8_t *in, size_t n)
{
    static const uint8_t at_cmd[] = "AT+CSQ\r";
    uint8_t ctrl  = (n > 0) ? in[0] : 0;
    size_t  chunk = (n > 1) ? (size_t)(in[1] % 65U) : 0;
    const uint8_t *stream = (n > HARNESS_HDR_BYTES) ? in + HARNESS_HDR_BYTES : in;
    size_t  len   = (n > HARNESS_HDR_BYTES) ? n - HARNESS_HDR_BYTES : 0;

    if (chunk == 0)
        chunk = (len > 0) ? len : 1;

    cmux_setup();
    g_bus.data = stream;
    g_bus.len  = len;

    if (ctrl & CTRL_CONNECT) {
        (void)modem_cmux_connect_async(&g_cmux);
        drain();
    }
    if (ctrl & CTRL_OPEN_DLCI1)
        (void)modem_pipe_open_async(g_dlci1_pipe);
    if (ctrl & CTRL_OPEN_DLCI2)
        (void)modem_pipe_open_async(g_dlci2_pipe);
    drain();

    size_t n_chunks = (len + chunk - 1) / chunk;
    size_t midpoint = n_chunks / 2;

    for (size_t c = 0; g_bus.pos < g_bus.len; c++) {
        size_t pos_before = g_bus.pos;

        g_bus.avail = MIN(g_bus.len, g_bus.pos + chunk);
        modem_pipe_notify_receive_ready(&g_bus_pipe);
        drain();
        if (g_bus.pos == pos_before)
            break;                 /* receive path stalled: stop feeding */

        if (ctrl & CTRL_APP_RX) {
            app_read(g_dlci1_pipe);
            app_read(g_dlci2_pipe);
        }
        if (ctrl & CTRL_APP_TX) {
            (void)modem_pipe_transmit(g_dlci1_pipe, at_cmd, sizeof(at_cmd) - 1);
            drain();
        }
        if (ctrl & CTRL_TIMERS) {
            cmux_mock_time_advance(T1_FIRE_MS);
            drain();
        }
        if (c == midpoint) {
            if (ctrl & CTRL_CLOSE_DLCI1)
                (void)modem_pipe_close_async(g_dlci1_pipe);
            if (ctrl & CTRL_DISCONNECT)
                (void)modem_cmux_disconnect_async(&g_cmux);
            drain();
        }
    }

    check_post_conditions();
#ifdef CMUX_HARNESS_TRACE
    fprintf(stderr,
            "[trace] ctrl=0x%02x chunk=%zu stream=%zu consumed=%zu tx=%zu | cmux=%d rx_state=%d "
            "flow=%d | dlci1=%d dlci2=%d | app_events open=%u rx=%u idle=%u closed=%u\n",
            ctrl, chunk, len, g_bus.pos, g_bus.tx_bytes, (int)g_cmux.state,
            (int)g_cmux.receive_state, (int)g_cmux.flow_control_on, (int)g_dlci1.state,
            (int)g_dlci2.state, g_app_events[0], g_app_events[1], g_app_events[2],
            g_app_events[3]);
#endif
    modem_cmux_release(&g_cmux);
    drain();
}

/* ----------------------------------------------------------- entry points */

static void fuzz_cmux_entry_fd(int fd)
{
    static uint8_t input_buf[HARNESS_BUF_SIZE];
    ssize_t n = read(fd, input_buf, sizeof(input_buf));

    fuzz_cmux_one_input(input_buf, (n > 0) ? (size_t)n : 0U);
}

int main(int argc, char **argv)
{
#ifdef __AFL_HAVE_MANUAL_CONTROL
    __AFL_INIT();
    while (__AFL_LOOP(1000)) {
#endif
        if (argc > 1 && argv[1] != NULL) {
            int fd = open(argv[1], O_RDONLY);
            if (fd < 0)
                return 1;
            fuzz_cmux_entry_fd(fd);
            close(fd);
        } else {
            fuzz_cmux_entry_fd(STDIN_FILENO);
        }
#ifdef __AFL_HAVE_MANUAL_CONTROL
    }
#endif
    return 0;
}

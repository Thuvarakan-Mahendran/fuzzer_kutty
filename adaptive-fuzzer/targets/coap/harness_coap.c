/*
 * harness_coap.c - AFL++ harness for the Zephyr v3.7.0 CoAP library
 * (subsys/net/lib/coap/coap.c and coap_link_format.c, unmodified).
 *
 * Models a CoAP device in the style of samples/net/sockets/coap_server and
 * coap_client: a sequence of UDP datagrams arrives from one peer.
 *   server role: each datagram is parsed and dispatched with
 *                coap_handle_request() to a resource table (plain GET/PUT,
 *                block-wise GET and POST (Block2/Block1), Observe, and
 *                .well-known/core); the handler builds the response, which is
 *                parsed back.
 *   client role: two requests are outstanding (pending + reply); each
 *                datagram is matched with coap_response_received() and
 *                coap_pending_received(), and block-wise state is advanced.
 *
 * Input layout
 *   byte 0    flags   bit0 client role   bit1 peer is IPv6
 *   then up to 8 datagrams, each [length (1 byte)][datagram bytes]
 *
 * Invariant: every response the library builds must parse again. FUZZING ONLY.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <zephyr/net/coap.h>
#include <zephyr/net/coap_link_format.h>

const char *__asan_default_options(void) { return "detect_leaks=0"; }

#define INPUT_MAX     1024U
#define MAX_DGRAMS    8
#define MAX_OPTS      16
#define RESP_MAX      256U

#define HARNESS_CHECK(cond)                                                    \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[COAP_HARNESS_INVARIANT] %s:%d: %s\n", __FILE__,  \
                    __LINE__, #cond);                                          \
            abort();                                                           \
        }                                                                      \
    } while (0)

static struct sockaddr peer;
static uint8_t resp_buf[RESP_MAX];
static uint8_t stored[64];
static size_t stored_len;
static struct coap_block_context get_ctx, post_ctx, client_ctx;
static struct coap_observer observers[3];
static uint32_t obs_seq;
static struct coap_resource resources[];

/* Every response we build must be a valid CoAP message. */
static void reparse(const struct coap_packet *resp)
{
    struct coap_packet chk;
    struct coap_option opts[MAX_OPTS];
    static uint8_t copy[RESP_MAX];
    memcpy(copy, resp->data, resp->offset);
    HARNESS_CHECK(coap_packet_parse(&chk, copy, resp->offset, opts, MAX_OPTS) == 0);
    if (getenv("HARNESS_VERBOSE"))
        fprintf(stderr, "response code=0x%02x len=%u\n", coap_header_get_code(&chk), resp->offset);
}

static int start_ack(struct coap_packet *resp, const struct coap_packet *req, uint8_t code)
{
    uint8_t token[COAP_TOKEN_MAX_LEN];
    uint8_t tkl = coap_header_get_token(req, token);
    uint8_t type = coap_header_get_type(req) == COAP_TYPE_CON ? COAP_TYPE_ACK : COAP_TYPE_NON_CON;
    return coap_packet_init(resp, resp_buf, sizeof(resp_buf), COAP_VERSION_1, type, tkl, token,
                            code, coap_header_get_id(req));
}

static int simple_get(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    struct coap_packet resp;
    if (start_ack(&resp, req, COAP_RESPONSE_CODE_CONTENT) < 0)
        return -EINVAL;
    coap_append_option_int(&resp, COAP_OPTION_CONTENT_FORMAT, COAP_CONTENT_FORMAT_TEXT_PLAIN);
    if (coap_packet_append_payload_marker(&resp) == 0)
        coap_packet_append_payload(&resp, stored_len ? stored : (const uint8_t *)"21.5", stored_len ? stored_len : 4);
    reparse(&resp);
    return 0;
}

static int simple_put(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    uint16_t len;
    const uint8_t *p = coap_packet_get_payload(req, &len);
    stored_len = p ? MIN((size_t)len, sizeof(stored)) : 0;
    if (p)
        memcpy(stored, p, stored_len);
    (void)coap_get_option_int(req, COAP_OPTION_CONTENT_FORMAT);
    struct coap_packet resp;
    if (start_ack(&resp, req, COAP_RESPONSE_CODE_CHANGED) == 0)
        reparse(&resp);
    return 0;
}

static int large_get(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    static const char body[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                               "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    if (get_ctx.total_size == 0)
        coap_block_transfer_init(&get_ctx, COAP_BLOCK_32, sizeof(body) - 1);
    if (coap_update_from_block(req, &get_ctx) < 0)
        return -EINVAL;
    struct coap_packet resp;
    if (start_ack(&resp, req, COAP_RESPONSE_CODE_CONTENT) < 0)
        return -EINVAL;
    if (coap_append_block2_option(&resp, &get_ctx) < 0)
        return -EINVAL;
    size_t bs = coap_block_size_to_bytes(get_ctx.block_size);
    if (get_ctx.current < get_ctx.total_size && coap_packet_append_payload_marker(&resp) == 0)
        coap_packet_append_payload(&resp, (const uint8_t *)body + get_ctx.current,
                                   MIN(bs, get_ctx.total_size - get_ctx.current));
    reparse(&resp);
    if (coap_next_block(&resp, &get_ctx) == 0)
        memset(&get_ctx, 0, sizeof(get_ctx));
    return 0;
}

static int large_post(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    bool more = false;
    uint8_t num = 0;
    (void)coap_get_block1_option(req, &more, &num);
    if (post_ctx.total_size == 0)
        coap_block_transfer_init(&post_ctx, COAP_BLOCK_64, 0);
    if (coap_update_from_block(req, &post_ctx) < 0)
        return -EINVAL;
    uint16_t len;
    (void)coap_packet_get_payload(req, &len);
    struct coap_packet resp;
    if (start_ack(&resp, req, more ? COAP_RESPONSE_CODE_CONTINUE : COAP_RESPONSE_CODE_CREATED) < 0)
        return -EINVAL;
    if (coap_append_block1_option(&resp, &post_ctx) == 0)
        reparse(&resp);
    if (!more || coap_next_block(req, &post_ctx) == 0)
        memset(&post_ctx, 0, sizeof(post_ctx));
    return 0;
}

static int obs_get(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    if (coap_request_is_observe(req)) {
        int obs = coap_get_option_int(req, COAP_OPTION_OBSERVE);
        if (obs == 0) {
            struct coap_observer *o = coap_find_observer(observers, ARRAY_SIZE(observers), a, NULL, 0);
            if (!o) {
                o = coap_observer_next_unused(observers, ARRAY_SIZE(observers));
                if (o) {
                    coap_observer_init(o, req, a);
                    coap_register_observer(r, o);
                }
            }
        } else if (obs == 1) {
            uint8_t token[COAP_TOKEN_MAX_LEN];
            uint8_t tkl = coap_header_get_token(req, token);
            struct coap_observer *o = coap_find_observer_by_token(observers, ARRAY_SIZE(observers), token, tkl);
            if (o) {
                coap_remove_observer(r, o);
                memset(o, 0, sizeof(*o));
            }
        }
    }
    struct coap_packet resp;
    if (start_ack(&resp, req, COAP_RESPONSE_CODE_CONTENT) < 0)
        return -EINVAL;
    coap_append_option_int(&resp, COAP_OPTION_OBSERVE, obs_seq++);
    reparse(&resp);
    coap_resource_notify(r);
    return 0;
}

static void obs_notify(struct coap_resource *r, struct coap_observer *o)
{
    struct coap_packet n;
    if (coap_packet_init(&n, resp_buf, sizeof(resp_buf), COAP_VERSION_1, COAP_TYPE_NON_CON, o->tkl,
                         o->token, COAP_RESPONSE_CODE_CONTENT, coap_next_id()) == 0) {
        coap_append_option_int(&n, COAP_OPTION_OBSERVE, obs_seq);
        reparse(&n);
    }
}

static int wk_get(struct coap_resource *r, struct coap_packet *req, struct sockaddr *a, socklen_t l)
{
    struct coap_packet resp;
    if (coap_well_known_core_get(r, req, &resp, resp_buf, sizeof(resp_buf)) == 0)
        reparse(&resp);
    return 0;
}

static const char *const temp_path[] = {"sensors", "temp", NULL};
static const char *const large_path[] = {"large", NULL};
static const char *const upload_path[] = {"upload", NULL};
static const char *const obs_path[] = {"obs", NULL};
static const char *const wild_path[] = {"cfg", "+", "value", NULL};
static const char *const all_path[] = {"fw", "#", NULL};

static struct coap_resource resources[] = {
    {.get = wk_get, .path = COAP_WELL_KNOWN_CORE_PATH},
    {.get = simple_get, .put = simple_put, .path = temp_path},
    {.get = large_get, .path = large_path},
    {.post = large_post, .path = upload_path},
    {.get = obs_get, .notify = obs_notify, .path = obs_path},
    {.get = simple_get, .put = simple_put, .path = wild_path},
    {.get = simple_get, .post = large_post, .path = all_path},
    {},
};

/* ------------------------------------------------------------ client role */

static struct coap_reply replies[2];
static struct coap_pending pendings[2];
static uint8_t req_buf[2][64];
static int reply_cb(const struct coap_packet *resp, struct coap_reply *reply, const struct sockaddr *from)
{
    uint8_t num;
    (void)coap_get_block2_option(resp, &num);
    (void)coap_block_has_more((struct coap_packet *)resp);
    if (coap_update_from_block(resp, &client_ctx) == 0)
        (void)coap_next_block(resp, &client_ctx);
    uint16_t len;
    (void)coap_packet_get_payload(resp, &len);
    if (getenv("HARNESS_VERBOSE"))
        fprintf(stderr, "client reply matched, payload=%u\n", len);
    return 0;
}

static void client_setup(void)
{
    static const uint8_t tok0[] = {0xA1, 0xB2}, tok1[] = {0x01, 0x02, 0x03, 0x04};
    const uint8_t *toks[2] = {tok0, tok1};
    const uint8_t tkls[2] = {sizeof(tok0), sizeof(tok1)};
    struct coap_transmission_parameters params = coap_get_transmission_parameters();
    memset(&client_ctx, 0, sizeof(client_ctx));
    coap_block_transfer_init(&client_ctx, COAP_BLOCK_64, 0);
    for (int i = 0; i < 2; i++) {
        struct coap_packet req;
        coap_packet_init(&req, req_buf[i], sizeof(req_buf[i]), COAP_VERSION_1, COAP_TYPE_CON,
                         tkls[i], toks[i], i ? COAP_METHOD_POST : COAP_METHOD_GET, (uint16_t)(0x1000 + i));
        coap_packet_set_path(&req, i ? "upload" : "large");
        if (i == 0)
            coap_append_block2_option(&req, &client_ctx);
        coap_reply_init(&replies[i], &req);
        replies[i].reply = reply_cb;
        coap_pending_init(&pendings[i], &req, &peer, &params);
        coap_pending_cycle(&pendings[i]);
    }
}

static void handle_dgram(uint8_t *d, uint16_t len, bool client)
{
    struct coap_packet pkt;
    struct coap_option opts[MAX_OPTS];
    if (coap_packet_parse(&pkt, d, len, opts, MAX_OPTS) != 0)
        return;
    (void)coap_header_get_version(&pkt);
    (void)coap_find_options(&pkt, COAP_OPTION_URI_QUERY, opts, MAX_OPTS);
    if (!client) {
        if (coap_packet_is_request(&pkt)) {
            struct coap_option ro[MAX_OPTS];
            int n = coap_find_options(&pkt, COAP_OPTION_URI_PATH, ro, MAX_OPTS);
            (void)coap_handle_request(&pkt, resources, ro, n > 0 ? (uint8_t)n : 0, &peer, sizeof(peer));
        } else if (coap_header_get_type(&pkt) == COAP_TYPE_RESET) {
            struct coap_observer *o = coap_find_observer_by_addr(observers, ARRAY_SIZE(observers), &peer);
            if (o) {
                coap_remove_observer(&resources[4], o);
                memset(o, 0, sizeof(*o));
            }
        }
    } else {
        struct coap_pending *p = coap_pending_received(&pkt, pendings, ARRAY_SIZE(pendings));
        if (p)
            coap_pending_clear(p);
        (void)coap_response_received(&pkt, &peer, replies, ARRAY_SIZE(replies));
    }
}

static void fuzz_coap(const uint8_t *buf, size_t len)
{
    static uint8_t dgram[256];
    if (len < 1)
        return;
    uint8_t flags = buf[0];
    bool client = flags & 0x01;

    memset(&peer, 0, sizeof(peer));
    if (flags & 0x02) {
        struct sockaddr_in6 *a6 = net_sin6(&peer);
        a6->sin6_family = AF_INET6;
        a6->sin6_port = htons(5683);
        a6->sin6_addr.s6_addr[15] = 1;
    } else {
        struct sockaddr_in *a4 = net_sin(&peer);
        a4->sin_family = AF_INET;
        a4->sin_port = htons(5683);
        a4->sin_addr.s4_addr[0] = 192;
    }
    memset(&get_ctx, 0, sizeof(get_ctx));
    memset(&post_ctx, 0, sizeof(post_ctx));
    memset(observers, 0, sizeof(observers));
    for (size_t i = 0; i < ARRAY_SIZE(resources); i++)
        sys_slist_init(&resources[i].observers);
    stored_len = 0;
    obs_seq = 2;
    if (client)
        client_setup();

    size_t off = 1;
    for (int k = 0; k < MAX_DGRAMS && off < len; k++) {
        size_t dl = MIN((size_t)buf[off], len - off - 1);
        off++;
        memcpy(dgram, buf + off, dl);
        off += dl;
        handle_dgram(dgram, (uint16_t)dl, client);
    }
}

static void fuzz_entry_fd(int fd)
{
    static uint8_t buf[INPUT_MAX];
    ssize_t total = 0, r;
    while (total < (ssize_t)sizeof(buf) && (r = read(fd, buf + total, sizeof(buf) - total)) > 0)
        total += r;
    fuzz_coap(buf, (size_t)total);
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
            fuzz_entry_fd(fd);
            close(fd);
        } else {
            fuzz_entry_fd(STDIN_FILENO);
        }
#ifdef __AFL_HAVE_MANUAL_CONTROL
    }
#endif
    return 0;
}

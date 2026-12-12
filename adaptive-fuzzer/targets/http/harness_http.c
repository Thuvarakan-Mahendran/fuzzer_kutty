/*
 * harness_http.c - AFL++ harness for the Zephyr v3.7.0 HTTP/1.x parser
 * (subsys/net/lib/http/http_parser.c and http_parser_url.c, unmodified).
 *
 * Models the receive path of an HTTP server or client: bytes arrive from a
 * socket in chunks and are fed to http_parser_execute(); every URL is also run
 * through http_parser_parse_url(), as the Zephyr HTTP server does.
 *
 * Input layout
 *   byte 0    flags   bit0 response (else request)   bit1 HTTP_BOTH (auto-detect)
 *                     bit2 lenient headers           bit3 pause/resume after headers
 *                     bit4 CONNECT-style URL parsing
 *   byte 1    receive chunk size (byte % 97; 0 = whole stream at once)
 *   byte 2..  the byte stream (max 2048)
 *
 * After each execute() the harness checks the parser's own contract: the
 * number of bytes consumed never exceeds the chunk, and a parsed URL's field
 * offsets lie inside the URL. FUZZING ONLY.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <zephyr/net/http/parser.h>

const char *__asan_default_options(void) { return "detect_leaks=0"; }

#define HDR_BYTES   2U
#define STREAM_MAX  2048U
#define URL_MAX     512U

#define HARNESS_CHECK(cond)                                                    \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[HTTP_HARNESS_INVARIANT] %s:%d: %s\n", __FILE__,  \
                    __LINE__, #cond);                                          \
            abort();                                                           \
        }                                                                      \
    } while (0)

struct conn {
    char     url[URL_MAX];
    size_t   url_len;
    int      is_connect;
    unsigned headers, body_bytes, messages, chunks;
};

static int on_url(struct http_parser *p, const char *at, size_t len)
{
    struct conn *c = p->data;
    size_t n = MIN(len, URL_MAX - c->url_len);
    memcpy(c->url + c->url_len, at, n);
    c->url_len += n;
    return 0;
}

static int on_headers_complete(struct http_parser *p)
{
    struct conn *c = p->data;
    if (c->url_len) {
        struct http_parser_url u;
        http_parser_url_init(&u);
        if (http_parser_parse_url(c->url, c->url_len,
                                  c->is_connect || p->method == HTTP_CONNECT, &u) == 0) {
            for (int f = 0; f < UF_MAX; f++)
                if (u.field_set & (1 << f))
                    HARNESS_CHECK((size_t)u.field_data[f].off + u.field_data[f].len <= c->url_len);
        }
    }
    (void)http_should_keep_alive(p);
    (void)http_method_str((enum http_method)p->method);
    return 0;
}

static int on_header(struct http_parser *p, const char *at, size_t len)
{
    ((struct conn *)p->data)->headers++;
    return 0;
}

static int on_body(struct http_parser *p, const char *at, size_t len)
{
    ((struct conn *)p->data)->body_bytes += (unsigned)len;
    return 0;
}

static int on_message_begin(struct http_parser *p)
{
    struct conn *c = p->data;
    c->url_len = 0;
    return 0;
}

static int on_message_complete(struct http_parser *p)
{
    ((struct conn *)p->data)->messages++;
    (void)http_body_is_final(p);
    return 0;
}

static int on_chunk_header(struct http_parser *p)
{
    ((struct conn *)p->data)->chunks++;
    return 0;
}

static void fuzz_http(const uint8_t *buf, size_t len)
{
    if (len < HDR_BYTES)
        return;
    uint8_t flags = buf[0];
    size_t chunk = buf[1] % 97U;
    const char *data = (const char *)buf + HDR_BYTES;
    size_t n = len - HDR_BYTES;

    struct http_parser_settings s;
    http_parser_settings_init(&s);
    s.on_message_begin = on_message_begin;
    s.on_url = on_url;
    s.on_status = on_header;
    s.on_header_field = on_header;
    s.on_header_value = on_header;
    s.on_headers_complete = on_headers_complete;
    s.on_body = on_body;
    s.on_message_complete = on_message_complete;
    s.on_chunk_header = on_chunk_header;
    s.on_chunk_complete = on_chunk_header;

    struct conn c;
    memset(&c, 0, sizeof(c));
    c.is_connect = (flags & 0x10) ? 1 : 0;

    struct http_parser p;
    http_parser_init(&p, (flags & 0x02) ? HTTP_BOTH : (flags & 0x01) ? HTTP_RESPONSE : HTTP_REQUEST);
    p.data = &c;
    p.lenient_http_headers = (flags & 0x04) ? 1 : 0;

    size_t off = 0;
    while (off < n) {
        size_t step = chunk ? MIN(chunk, n - off) : n - off;
        size_t used = http_parser_execute(&p, &s, data + off, step);
        HARNESS_CHECK(used <= step);
        enum http_errno err = HTTP_PARSER_ERRNO(&p);
        if (err == HPE_PAUSED) {
            http_parser_pause(&p, 0);
            off += used;
            continue;
        }
        if (err != HPE_OK || p.upgrade) {
            (void)http_errno_name(err);
            (void)http_errno_description(err);
            break;
        }
        if ((flags & 0x08) && c.headers > 0 && !(c.messages & 1))
            http_parser_pause(&p, 1);
        off += used;
        if (used == 0)
            break;
    }
    if (HTTP_PARSER_ERRNO(&p) == HPE_OK && !p.upgrade)
        /* end of stream, as on a socket close */
        (void)http_parser_execute(&p, &s, data + n, 0);
    if (getenv("HARNESS_VERBOSE"))
        fprintf(stderr, "messages=%u headers=%u body=%u chunks=%u errno=%s\n", c.messages,
                c.headers, c.body_bytes, c.chunks, http_errno_name(HTTP_PARSER_ERRNO(&p)));
}

static void fuzz_entry_fd(int fd)
{
    static uint8_t buf[HDR_BYTES + STREAM_MAX];
    ssize_t total = 0, r;
    while (total < (ssize_t)sizeof(buf) && (r = read(fd, buf + total, sizeof(buf) - total)) > 0)
        total += r;
    fuzz_http(buf, (size_t)total);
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

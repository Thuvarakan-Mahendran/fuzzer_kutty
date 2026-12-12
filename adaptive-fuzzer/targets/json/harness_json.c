/*
 * harness_json.c - AFL++ harness for the Zephyr v3.7.0 JSON library
 * (lib/utils/json.c, unmodified).
 *
 * Models a device decoding a JSON configuration/telemetry message with
 * descriptor tables, as Zephyr applications and LwM2M/cloud samples do, then
 * re-encoding the decoded value.
 *
 * Input layout
 *   byte 0    mode (byte % 4)
 *               0  json_obj_parse() into the config object, then re-encode
 *               1  json_arr_parse() into an array of sensor objects, re-encode
 *               2  json_arr_separate_parse_object(): stream an array one object at a time
 *               3  json_escape() of the payload as a string
 *   byte 1..  the JSON text (max 1024)
 *
 * Re-encoding checks the library's own contract: json_calc_encoded_len()
 * must equal the number of bytes json_obj_encode() writes. FUZZING ONLY.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include <zephyr/data/json.h>

const char *__asan_default_options(void) { return "detect_leaks=0"; }

#define PAYLOAD_MAX 1024U

#define HARNESS_CHECK(cond)                                                    \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "[JSON_HARNESS_INVARIANT] %s:%d: %s\n", __FILE__,  \
                    __LINE__, #cond);                                          \
            abort();                                                           \
        }                                                                      \
    } while (0)

struct point {
    int32_t x;
    int32_t y;
};

struct sensor {
    const char *name;
    int32_t value;
    bool enabled;
    struct json_obj_token scale;          /* JSON_TOK_FLOAT: kept as text */
};

struct row {
    int32_t cells[4];
    size_t cells_len;
};

struct config {
    const char *device;
    int32_t interval;
    bool active;
    struct json_obj_token ratio;
    int32_t channels[8];
    size_t channels_len;
    struct point origin;
    struct sensor sensors[4];
    size_t sensors_len;
    const char *tags[4];
    size_t tags_len;
    struct json_obj_token blob;           /* JSON_TOK_OPAQUE */
    struct row matrix[3];
    size_t matrix_len;
};

struct sensor_list {
    struct sensor items[6];
    size_t items_len;
};

static const struct json_obj_descr point_descr[] = {
    JSON_OBJ_DESCR_PRIM(struct point, x, JSON_TOK_NUMBER),
    JSON_OBJ_DESCR_PRIM(struct point, y, JSON_TOK_NUMBER),
};

static const struct json_obj_descr sensor_descr[] = {
    JSON_OBJ_DESCR_PRIM(struct sensor, name, JSON_TOK_STRING),
    JSON_OBJ_DESCR_PRIM(struct sensor, value, JSON_TOK_NUMBER),
    JSON_OBJ_DESCR_PRIM(struct sensor, enabled, JSON_TOK_TRUE),
    JSON_OBJ_DESCR_PRIM(struct sensor, scale, JSON_TOK_FLOAT),
};

static const struct json_obj_descr row_descr[] = {
    JSON_OBJ_DESCR_ARRAY(struct row, cells, 4, cells_len, JSON_TOK_NUMBER),
};

static const struct json_obj_descr config_descr[] = {
    JSON_OBJ_DESCR_PRIM(struct config, device, JSON_TOK_STRING),
    JSON_OBJ_DESCR_PRIM(struct config, interval, JSON_TOK_NUMBER),
    JSON_OBJ_DESCR_PRIM(struct config, active, JSON_TOK_TRUE),
    JSON_OBJ_DESCR_PRIM(struct config, ratio, JSON_TOK_FLOAT),
    JSON_OBJ_DESCR_ARRAY(struct config, channels, 8, channels_len, JSON_TOK_NUMBER),
    JSON_OBJ_DESCR_OBJECT(struct config, origin, point_descr),
    JSON_OBJ_DESCR_OBJ_ARRAY(struct config, sensors, 4, sensors_len, sensor_descr,
                             ARRAY_SIZE(sensor_descr)),
    JSON_OBJ_DESCR_ARRAY(struct config, tags, 4, tags_len, JSON_TOK_STRING),
    JSON_OBJ_DESCR_PRIM(struct config, blob, JSON_TOK_OPAQUE),
    JSON_OBJ_DESCR_ARRAY_ARRAY(struct config, matrix, 3, matrix_len, row_descr,
                               ARRAY_SIZE(row_descr)),
};

static const struct json_obj_descr sensor_list_descr[] = {
    JSON_OBJ_DESCR_OBJ_ARRAY(struct sensor_list, items, 6, items_len, sensor_descr,
                             ARRAY_SIZE(sensor_descr)),
};

static char text[PAYLOAD_MAX + 1];
static char out[8 * PAYLOAD_MAX];

/* Undecoded strings/tokens must still be encodable: start from valid defaults. */
static void sensor_defaults(struct sensor *s)
{
    static char one[] = "1";
    s->name = "";
    s->scale.start = one;
    s->scale.length = 1;
}

static void config_defaults(struct config *c)
{
    static char zero[] = "0", nul[] = "null";
    memset(c, 0, sizeof(*c));
    c->device = "";
    c->ratio.start = zero;
    c->ratio.length = 1;
    c->blob.start = nul;
    c->blob.length = 4;
    for (size_t i = 0; i < ARRAY_SIZE(c->sensors); i++)
        sensor_defaults(&c->sensors[i]);
    for (size_t i = 0; i < ARRAY_SIZE(c->tags); i++)
        c->tags[i] = "";
}

static void check_encode(const struct json_obj_descr *d, size_t n, const void *val, bool arr)
{
    ssize_t need = arr ? json_calc_encoded_arr_len(d, val) : json_calc_encoded_len(d, n, val);
    if (need < 0 || (size_t)need >= sizeof(out))
        return;
    memset(out, 0, sizeof(out));
    int rc = arr ? json_arr_encode_buf(d, val, out, (size_t)need + 1)
                 : json_obj_encode_buf(d, n, val, out, (size_t)need + 1);
    HARNESS_CHECK(rc == 0);
    HARNESS_CHECK(strlen(out) == (size_t)need);
}

static void fuzz_json(const uint8_t *buf, size_t len)
{
    if (len < 1)
        return;
    uint8_t mode = buf[0] % 4U;
    size_t n = MIN(len - 1, (size_t)PAYLOAD_MAX);
    memcpy(text, buf + 1, n);
    text[n] = '\0';

    switch (mode) {
    case 0: {
        struct config c;
        config_defaults(&c);
        int64_t ret = json_obj_parse(text, n, config_descr, ARRAY_SIZE(config_descr), &c);
        if (getenv("HARNESS_VERBOSE"))
            fprintf(stderr, "obj_parse=%lld sensors=%zu matrix=%zu\n", (long long)ret,
                    c.sensors_len, c.matrix_len);
        if (ret > 0)
            check_encode(config_descr, ARRAY_SIZE(config_descr), &c, false);
        break;
    }
    case 1: {
        struct sensor_list l;
        memset(&l, 0, sizeof(l));
        for (size_t i = 0; i < ARRAY_SIZE(l.items); i++)
            sensor_defaults(&l.items[i]);
        int rc = json_arr_parse(text, n, sensor_list_descr, &l);
        if (getenv("HARNESS_VERBOSE"))
            fprintf(stderr, "arr_parse=%d items=%zu\n", rc, l.items_len);
        if (rc == 0)
            check_encode(sensor_list_descr, 1, &l, true);
        break;
    }
    case 2: {
        struct json_obj obj;
        if (json_arr_separate_object_parse_init(&obj, text, n) == 0) {
            for (int i = 0; i < 16; i++) {
                struct sensor s;
                memset(&s, 0, sizeof(s));
                sensor_defaults(&s);
                int rc = json_arr_separate_parse_object(&obj, sensor_descr,
                                                        ARRAY_SIZE(sensor_descr), &s);
                if (getenv("HARNESS_VERBOSE"))
                    fprintf(stderr, "separate[%d]=%d\n", i, rc);
                if (rc <= 0)
                    break;
                check_encode(sensor_descr, ARRAY_SIZE(sensor_descr), &s, false);
            }
        }
        break;
    }
    default: {
        static char esc[2 * PAYLOAD_MAX + 2];
        size_t sl = strlen(text);
        size_t need = json_calc_escaped_len(text, sl);
        memcpy(esc, text, sl + 1);
        size_t l2 = sl;
        ssize_t rc = json_escape(esc, &l2, sizeof(esc));
        if (rc == 0)
            HARNESS_CHECK(l2 == need);
        break;
    }
    }
}

static void fuzz_entry_fd(int fd)
{
    static uint8_t buf[1 + PAYLOAD_MAX];
    ssize_t total = 0, r;
    while (total < (ssize_t)sizeof(buf) && (r = read(fd, buf + total, sizeof(buf) - total)) > 0)
        total += r;
    fuzz_json(buf, (size_t)total);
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

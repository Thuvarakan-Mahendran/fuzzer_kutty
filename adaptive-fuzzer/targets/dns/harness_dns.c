/*
 * harness_dns.c - AFL++ harness for the Zephyr v3.7.0 DNS message codec
 * (subsys/net/lib/dns/dns_pack.c, unmodified).
 *
 * Models the two receive paths that use it:
 *   resolver   a reply to an A/AAAA query, checked exactly as
 *              dns_validate_msg() in resolve.c does (header, question, the
 *              answer loop with CNAME chasing, the CNAME copied with
 *              dns_copy_qname() and re-queried with dns_msg_pack_query());
 *   responder  an mDNS/LLMNR query, unpacked as mdns_responder.c does
 *              (mdns_unpack_query_header(), dns_unpack_query() per question).
 *
 * Input layout
 *   byte 0    flags   bit0 responder path (else resolver)   bit1 AAAA query (else A)
 *   byte 1..  the DNS message (truncated to DNS_RESOLVER_MAX_BUF_SIZE = 512, as in Zephyr)
 *
 * FUZZING ONLY.
 */
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "dns_pack.h"

const char *__asan_default_options(void) { return "detect_leaks=0"; }

/* from resolve.c */
#define DNS_QUERY_POS 0x0c
#define DNS_IPV4_LEN  sizeof(struct in_addr)
#define DNS_IPV6_LEN  sizeof(struct in6_addr)

/* Buffer sizes as in Zephyr v3.7.0: messages are truncated to
 * DNS_RESOLVER_MAX_BUF_SIZE (dns_read() in resolve.c, mdns_responder.c); the
 * responder unpacks names into a DNS_RESOLVER_MAX_BUF_SIZE net_buf
 * (mdns_msg_pool); the resolver copies a CNAME into a
 * CONFIG_DNS_RESOLVER_MAX_QUERY_LEN net_buf (dns_qname_pool). */
#define DNS_RESOLVER_MAX_BUF_SIZE        512U
#define CONFIG_DNS_RESOLVER_MAX_QUERY_LEN 255U
#define MSG_MAX     DNS_RESOLVER_MAX_BUF_SIZE

static uint8_t msg[MSG_MAX];
static uint8_t name_store[DNS_RESOLVER_MAX_BUF_SIZE];
static uint8_t query_out[DNS_NAME_MAX_SIZE + DNS_MSG_HEADER_SIZE + 8];

static int verbose;

/* resolve.c dns_validate_msg(), without the resolver's query table */
static int validate_reply(struct dns_msg_t *dns_msg, bool aaaa)
{
    uint32_t ttl;
    int answer_ptr = DNS_QUERY_POS, items = 0, ret;
    enum dns_rr_type answer_type = DNS_RR_TYPE_INVALID;
    uint8_t addr[16];

    if (dns_msg->msg_size < 4)
        return -1;
    uint16_t id = dns_unpack_header_id(dns_msg->msg);
    if (dns_header_rcode(dns_msg->msg) == DNS_HEADER_REFUSED)
        return -1;
    if (dns_header_qr(dns_msg->msg) == DNS_QUERY)
        return 0;
    if (dns_unpack_response_header(dns_msg, id) < 0)
        return -1;
    if (dns_header_qdcount(dns_msg->msg) != 1 && id > 0)
        return -1;
    if (dns_unpack_response_query(dns_msg) < 0) {
        if (id > 0)
            return -1;
        dns_msg->answer_offset = dns_msg->query_offset;   /* mDNS: no question */
    }

    for (int i = 0; i < dns_header_ancount(dns_msg->msg); i++) {
        ret = dns_unpack_answer(dns_msg, answer_ptr, &ttl, &answer_type);
        if (ret < 0)
            return -1;
        switch (dns_msg->response_type) {
        case DNS_RESPONSE_IP: {
            int size = aaaa ? DNS_IPV6_LEN : DNS_IPV4_LEN;
            if (answer_type != (aaaa ? DNS_RR_TYPE_AAAA : DNS_RR_TYPE_A))
                return -1;
            if (dns_msg->response_length < size ||
                dns_msg->response_position + size > dns_msg->msg_size)
                return -1;
            memcpy(addr, dns_msg->msg + dns_msg->response_position, size);
            items++;
            break;
        }
        case DNS_RESPONSE_CNAME_NO_IP:
            answer_ptr = dns_msg->response_position;
            break;
        default:
            return -1;
        }
        dns_msg->answer_offset += dns_msg->response_position - dns_msg->answer_offset;
        dns_msg->answer_offset += dns_msg->response_length;
    }

    if (items == 0 && dns_msg->response_type == DNS_RESPONSE_CNAME_NO_IP) {
        struct net_buf cname = {.data = name_store, .len = 0, .size = CONFIG_DNS_RESOLVER_MAX_QUERY_LEN};
        ret = dns_copy_qname(cname.data, &cname.len, net_buf_max_len(&cname), dns_msg,
                             dns_msg->response_position);
        if (ret < 0)
            return -1;
        /* query again for the CNAME target */
        uint16_t qlen = 0;
        (void)dns_msg_pack_query(query_out, &qlen, sizeof(query_out), cname.data, cname.len,
                                 (uint16_t)(id + 1), aaaa ? DNS_RR_TYPE_AAAA : DNS_RR_TYPE_A);
        if (verbose)
            fprintf(stderr, "cname len=%u requery len=%u\n", cname.len, qlen);
        return 1;
    }
    if (verbose)
        fprintf(stderr, "answers with address: %d\n", items);
    return items;
}

/* mdns_responder.c dns_read(): every question of an incoming query */
static void responder_query(struct dns_msg_t *dns_msg)
{
    int queries = mdns_unpack_query_header(dns_msg, NULL);
    if (queries < 0)
        return;
    do {
        enum dns_rr_type qtype;
        enum dns_class qclass;
        struct net_buf result = {.data = name_store, .len = 0, .size = sizeof(name_store)};
        memset(result.data, 0, net_buf_tailroom(&result));
        if (dns_unpack_query(dns_msg, &result, &qtype, &qclass) < 0)
            return;
        const char *lquery = strrchr((const char *)result.data + 1, '.');
        if (verbose)
            fprintf(stderr, "query '%s' type %s\n", (const char *)result.data, dns_qtype_to_str(qtype));
        if (!lquery || memcmp(lquery, ".local", 7))
            continue;
        if (!strncasecmp("zephyr", (const char *)result.data + 1, 6) && lquery == (const char *)result.data + 7) {
            uint16_t qlen = 0;
            (void)dns_msg_pack_query(query_out, &qlen, sizeof(query_out), result.data + 1,
                                     (uint16_t)(result.len - 1), 0, qtype);
        }
    } while (--queries);
}

static void fuzz_dns(const uint8_t *buf, size_t len)
{
    if (len < 1)
        return;
    uint8_t flags = buf[0];
    size_t n = MIN(len - 1, (size_t)MSG_MAX);
    memcpy(msg, buf + 1, n);
    struct dns_msg_t dns_msg = DNS_MSG_INIT(msg, (uint16_t)n);
    if (flags & 0x01)
        responder_query(&dns_msg);
    else
        (void)validate_reply(&dns_msg, flags & 0x02);
}

static void fuzz_entry_fd(int fd)
{
    static uint8_t buf[1 + 1024];
    ssize_t total = 0, r;
    while (total < (ssize_t)sizeof(buf) && (r = read(fd, buf + total, sizeof(buf) - total)) > 0)
        total += r;
    fuzz_dns(buf, (size_t)total);
}

int main(int argc, char **argv)
{
    verbose = getenv("HARNESS_VERBOSE") != NULL;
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

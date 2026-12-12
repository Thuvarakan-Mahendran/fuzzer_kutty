/* zshim stand-in for <zephyr/net/net_ip.h>: Zephyr's own address types (not the
 * POSIX ones), so struct sockaddr is large enough for IPv6 as in Zephyr. */
#ifndef ZSHIM_NET_IP_H
#define ZSHIM_NET_IP_H
#include "../../zshim.h"

/* Same type and guard as glibc, so harness files that include <unistd.h> agree.
 * (No <unistd.h> here: coap.c defines a static function named read().) */
#ifndef __socklen_t_defined
typedef unsigned int socklen_t;
#define __socklen_t_defined
#endif
typedef unsigned short sa_family_t;
#define AF_UNSPEC 0
#define AF_INET   1
#define AF_INET6  2

struct in_addr {
    union {
        uint8_t  s4_addr[4];
        uint16_t s4_addr16[2];
        uint32_t s4_addr32[1];
        uint32_t s_addr;
    };
};
struct in6_addr {
    union {
        uint8_t  s6_addr[16];
        uint16_t s6_addr16[8];
        uint32_t s6_addr32[4];
    };
};
struct sockaddr_in6 {
    sa_family_t     sin6_family;
    uint16_t        sin6_port;
    struct in6_addr sin6_addr;
    uint8_t         sin6_scope_id;
};
struct sockaddr_in {
    sa_family_t    sin_family;
    uint16_t       sin_port;
    struct in_addr sin_addr;
};
#define NET_SOCKADDR_MAX_SIZE (sizeof(struct sockaddr_in6))
struct sockaddr {
    sa_family_t sa_family;
    char data[NET_SOCKADDR_MAX_SIZE - sizeof(sa_family_t)];
};

static inline struct sockaddr_in6 *net_sin6(const struct sockaddr *addr) { return (struct sockaddr_in6 *)addr; }
static inline struct sockaddr_in *net_sin(const struct sockaddr *addr) { return (struct sockaddr_in *)addr; }
static inline bool net_ipv4_addr_cmp(const struct in_addr *a, const struct in_addr *b) { return a->s_addr == b->s_addr; }
static inline bool net_ipv6_addr_cmp(const struct in6_addr *a, const struct in6_addr *b) { return memcmp(a, b, sizeof(*a)) == 0; }
static inline bool net_ipv6_is_addr_unspecified(const struct in6_addr *a)
{
    static const struct in6_addr z;
    return memcmp(a, &z, sizeof(z)) == 0;
}
#define net_ipaddr_copy(dest, src) (*(dest) = *(src))
#define htons(x) sys_cpu_to_be16(x)
#define ntohs(x) sys_be16_to_cpu(x)
#define htonl(x) sys_cpu_to_be32(x)
#define ntohl(x) sys_be32_to_cpu(x)
#endif

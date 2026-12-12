/* zshim stand-in for <zephyr/net/buf.h>: a flat buffer with Zephyr's
 * tailroom assertions on every add (as net_buf_simple_add with CONFIG_ASSERT=y). */
#ifndef ZSHIM_NET_BUF_H
#define ZSHIM_NET_BUF_H
#include "../../zshim.h"
struct net_buf {
    uint8_t  *data;
    uint16_t  len;
    uint16_t  size;
};
static inline size_t net_buf_tailroom(const struct net_buf *b) { return (size_t)b->size - b->len; }
static inline size_t net_buf_max_len(const struct net_buf *b) { return b->size; }
static inline void *net_buf_add(struct net_buf *b, size_t len)
{
    uint8_t *tail = b->data + b->len;
    __ASSERT_NO_MSG(net_buf_tailroom(b) >= len);
    b->len += (uint16_t)len;
    return tail;
}
static inline void *net_buf_add_mem(struct net_buf *b, const void *mem, size_t len)
{
    return memcpy(net_buf_add(b, len), mem, len);
}
static inline uint8_t *net_buf_add_u8(struct net_buf *b, uint8_t val)
{
    uint8_t *u8 = (uint8_t *)net_buf_add(b, 1);
    *u8 = val;
    return u8;
}
#endif

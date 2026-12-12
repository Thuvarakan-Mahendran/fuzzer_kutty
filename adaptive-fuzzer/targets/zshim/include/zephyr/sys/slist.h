/* zshim stand-in for <zephyr/sys/slist.h>: the subset the parsers use. */
#ifndef ZSHIM_SLIST_H
#define ZSHIM_SLIST_H
#include "../../zshim.h"
typedef struct _snode { struct _snode *next; } sys_snode_t;
typedef struct { sys_snode_t *head, *tail; } sys_slist_t;
static inline void sys_slist_init(sys_slist_t *l) { l->head = l->tail = NULL; }
static inline bool sys_slist_is_empty(const sys_slist_t *l) { return l->head == NULL; }
static inline sys_snode_t *sys_slist_peek_head(const sys_slist_t *l) { return l->head; }
static inline sys_snode_t *sys_slist_peek_next(const sys_snode_t *n) { return n ? n->next : NULL; }
static inline void sys_slist_append(sys_slist_t *l, sys_snode_t *n)
{
    n->next = NULL;
    if (!l->tail) { l->head = l->tail = n; } else { l->tail->next = n; l->tail = n; }
}
static inline bool sys_slist_find_and_remove(sys_slist_t *l, sys_snode_t *n)
{
    sys_snode_t *prev = NULL;
    for (sys_snode_t *t = l->head; t; prev = t, t = t->next) {
        if (t != n)
            continue;
        if (prev) prev->next = t->next; else l->head = t->next;
        if (l->tail == t) l->tail = prev;
        t->next = NULL;
        return true;
    }
    return false;
}
#define SYS_SLIST_FOR_EACH_NODE(l, n) for ((n) = (l)->head; (n); (n) = (n)->next)
#define SYS_SLIST_CONTAINER(ln, cn, f) ((ln) ? CONTAINER_OF(ln, __typeof__(*(cn)), f) : NULL)
#define SYS_SLIST_FOR_EACH_CONTAINER(l, cn, f) \
    for ((cn) = SYS_SLIST_CONTAINER((l)->head, cn, f); (cn); \
         (cn) = SYS_SLIST_CONTAINER((cn)->f.next, cn, f))
#endif

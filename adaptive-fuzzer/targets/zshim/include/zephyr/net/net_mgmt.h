/* zshim stand-in for <zephyr/net/net_mgmt.h>: events are dropped. */
#ifndef ZSHIM_NET_MGMT_H
#define ZSHIM_NET_MGMT_H
#include "../../zshim.h"
#define NET_MGMT_EVENT_BIT     BIT(31)
#define NET_MGMT_LAYER_L4      3
#define NET_MGMT_LAYER(l)      ((uint32_t)(l) << 28)
#define NET_MGMT_LAYER_CODE(c) ((uint32_t)(c) << 16)
struct net_if;
#define net_mgmt_event_notify(ev, iface) do { (void)(ev); } while (0)
#define net_mgmt_event_notify_with_info(ev, iface, info, len) do { (void)(ev); (void)(info); (void)(len); } while (0)
#endif

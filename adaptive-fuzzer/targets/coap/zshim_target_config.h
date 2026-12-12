/* Kconfig values for the CoAP target: the v3.7.0 defaults (subsys/net/lib/coap/Kconfig). */
#define CONFIG_COAP_LOG_LEVEL               0
#define CONFIG_COAP_INIT_ACK_TIMEOUT_MS     2000
#define CONFIG_COAP_RANDOMIZE_ACK_TIMEOUT   1
#define CONFIG_COAP_ACK_RANDOM_PERCENT      150
#define CONFIG_COAP_MAX_RETRANSMIT          4
#define CONFIG_COAP_BACKOFF_PERCENT         200
#define CONFIG_COAP_URI_WILDCARD            1
/* CONFIG_COAP_WELL_KNOWN_BLOCK_WISE stays at its default (n): with =y, v3.7.0
 * coap_link_format.c does not compile (definition and header disagree on const). */

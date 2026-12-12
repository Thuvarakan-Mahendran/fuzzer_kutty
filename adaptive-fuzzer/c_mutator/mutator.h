/*
 * mutator.h – AFL++ custom mutator state structure (ENV-2, ENV-3, ENV-10).
 *
 * One mutator_state_t is allocated in afl_custom_init() and freed in
 * afl_custom_deinit().  Persists across the entire fuzzing campaign.
 */

#ifndef MUTATOR_H
#define MUTATOR_H

#include "../../AFLplusplus/include/afl-fuzz.h"
#include "protocol.h"
#include "lava_bug_shm.h"
#include "aggregator.h"
#include "operators.h"
#include "socket_client.h"
#include "trace_collector.h"

#include <stdio.h>

/* ENV-10: Default max buffer size: 1 MiB (matches standard AFL++ MAX_FILE).
 * Hard upper bound: 16 MiB to guard against runaway allocations. */
#define MUTATOR_DEFAULT_MAX_SIZE (1024UL * 1024UL)
#define MUTATOR_MAX_ALLOWED_SIZE (16UL * 1024UL * 1024UL)

/* Backward-compatible alias for Modbus RTU frame cap reference */
#define MODBUS_FRAME_MAX_SIZE    256UL

/* Default receive timeout (ms) for synchronous PPO & DL IPC */
#define PPO_IPC_TIMEOUT_MS       10000U
#define DL_IPC_TIMEOUT_MS        5000U

/* Ring buffer capacity for continuous DL energy z-score scaling (DL-4) */
#define DL_ENERGY_RING_CAP       128U

/* Maximum supported LAVA bug ID for O(1) bitset lookup (1,000,000 bits = 125 KB) */
#define LAVA_MAX_BUG_ID          1000000U
#define LAVA_BITSET_BYTES        ((LAVA_MAX_BUG_ID + 7U) / 8U)

/* -------------------------------------------------------------------------
 * mutator_state_t – Persistent per-campaign mutator state
 * ------------------------------------------------------------------------- */
typedef struct {
    afl_state_t   *afl;                /* Pointer to live AFL++ state (NULL in unit tests) */
    aggregator_t   agg;                /* Feedback aggregator (snapshot + 70-D history)    */
    ipc_client_t  *ipc;                /* Decoupled IPC client handle for PPO              */
    ipc_client_t  *dl_ipc;             /* Decoupled IPC client handle for DL daemon        */
    trace_buffer_t trace_buf;          /* Buffer for storing calibrated seed traces        */

    /* ENV-10: Validated dynamic buffer management */
    uint8_t       *out_buf;            /* Heap buffer for the mutated output frame         */
    size_t         configured_limit;   /* Configured per-target max size (bytes)           */
    size_t         allocated_capacity; /* Actual malloc'd byte capacity of out_buf         */
    size_t         max_size;           /* Alias equal to configured_limit                  */
    size_t         last_mutated_len;   /* Length of most recently emitted mutant           */
    uint64_t       skipped_oversize_count; /* Count of inputs rejected > effective_max     */
    uint64_t       skipped_empty_count;    /* Count of empty/zero-cap inputs skipped       */

    /* Action attribution & continuous DL energy scaling */
    uint16_t       last_action;        /* Last scheduled and applied operator ID           */
    uint8_t        has_pending_action; /* 1 once >= 1 mutation scheduled & awaiting harvest*/
    float          dl_q_ring[DL_ENERGY_RING_CAP];
    uint32_t       dl_q_count;
    uint32_t       dl_q_pos;
    /* Seed-boundary attribution: AFL++ execution counter when our last mutant
     * was handed out, and which queue entries have been fuzzed before (their
     * first fuzz_one starts with AFL++ trimming them). */
    uint64_t       execs_at_last_mutant;
    uint8_t       *visited_seeds;
    size_t         visited_cap;
    /* Optional per-seed operator statistics (FUZZ_OP_SEED_LOG=<csv path>): does
     * the best operator differ between seeds of one target? */
    struct seed_op_stats *seed_ops;
    size_t         seed_ops_cap;
    char           seed_ops_path[512];
    float          last_energy_scale;  /* Active DL energy multiplier in [0.2, 4.0]        */

    /* ENV-3: Shared-memory LAVA bug-event channel, oracle & deduplication */
    lava_bug_shm_t *lava_shm;          /* Mapped MAP_SHARED bug-event channel (or NULL)    */
    int             lava_shm_fd;       /* File descriptor backing lava_shm (-1 if unused)  */
    char            lava_shm_path[256];
    uint8_t        *valid_bug_bits;    /* Bitset of validated oracle bug IDs (or NULL)     */
    uint8_t        *seen_bug_bits;     /* Bitset of campaign-discovered bug IDs (or NULL)  */
    uint8_t         has_oracle_file;   /* 1 if LAVA_VALIDATED_BUGS_FILE loaded             */
    uint32_t        unique_valid_bugs; /* Count of distinct validated bugs discovered      */
    uint32_t        unique_unvalid_bugs;
    char            witness_dir[256];  /* Directory to retain first-trigger inputs         */
    FILE           *bug_events_fp;     /* Line-buffered bug_events.jsonl handle (or NULL)  */
    char            target_name[64];   /* Campaign target identifier                       */
    double          start_monotonic_s; /* Campaign start monotonic timestamp               */
} mutator_state_t;

/**
 * mutator_parse_max_size_str – Strictly validate a max-size string (ENV-10 Step 2).
 *
 * Returns 1 on success and writes validated size into *out_size; returns 0 on
 * empty, negative, non-numeric, zero, overflowing, or > MUTATOR_MAX_ALLOWED_SIZE input.
 * When val is NULL, writes MUTATOR_DEFAULT_MAX_SIZE and returns 1.
 */
int mutator_parse_max_size_str(const char *val, size_t *out_size);

/* AFL++ Custom Mutator API entry points */
mutator_state_t *afl_custom_init(afl_state_t *afl, unsigned int seed);

uint8_t afl_custom_queue_new_entry(mutator_state_t *data,
                                   const uint8_t *filename_new_queue,
                                   const uint8_t *filename_orig_queue);

uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename);

uint32_t afl_custom_fuzz_count(mutator_state_t *data, const uint8_t *buf, size_t buf_size);

size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf,
                       size_t add_buf_size, size_t max_size);

void afl_custom_deinit(mutator_state_t *data);

#endif /* MUTATOR_H */

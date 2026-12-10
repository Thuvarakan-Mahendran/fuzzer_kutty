/*
 * trace_collector.h – Execution trace recording & storage for DL Seed Optimizer.
 *
 * Implements trace buffering and on-disk serialization to /dev/shm.
 * Binary format matches dl_seed_optimizer.trace_reader:
 *   [uint32_t seed_id][uint32_t trace_len][uint16_t edge_ids...]
 */

#ifndef TRACE_COLLECTOR_H
#define TRACE_COLLECTOR_H

#include <stdint.h>
#include <stddef.h>

#define TRACE_DIR_DEFAULT "/dev/shm/afl_dl_traces"
/* Trace directory: $AFL_DL_TRACE_DIR if set (one per campaign, so parallel
 * campaigns do not share or delete each other's traces), else the default. */
const char *trace_dir_path(void);
#define TRACE_DIR (trace_dir_path())
#define TRACE_INITIAL_CAPACITY 4096

/* Fault metadata flags (matching protocol.h struct trace_step) */
#define TRACE_FAULT_NONE    0x00
#define TRACE_FAULT_CRASH   0x01
#define TRACE_FAULT_HANG    0x02
#define TRACE_FAULT_TIMEOUT 0x04

/* Trace step structure for metadata-rich trace serialization (DL-2) */
struct trace_step_record {
    uint16_t edge_id;        /* Branch identifier */
    uint8_t  hit_count_bin;  /* Hit count bucket [0..7] */
    uint8_t  fault_flags;    /* Bit 0: crash, Bit 1: hang, Bit 2: timeout */
} __attribute__((packed));

typedef struct {
    uint32_t  seed_id;
    uint16_t *edges;        /* Dynamic buffer of edge IDs */
    uint32_t  len;          /* Number of recorded edge entries */
    uint32_t  capacity;     /* Allocated capacity in entries */
} trace_buffer_t;

/* Initialize trace storage directory in /dev/shm */
int trace_collector_init(void);

/* Initialize or reset a trace buffer for a new seed */
void trace_begin(trace_buffer_t *buf, uint32_t seed_id);

/* Append an edge ID to the trace (sequential event recording) */
void trace_append_edge(trace_buffer_t *buf, uint16_t edge_id);

/* Extract hit edges from AFL++ bitmap into trace buffer.
 * Note (DL-1): Scans bitmap indices in ascending order (0..bitmap_size-1),
 * producing an index-sorted path-membership feature set. */
uint32_t trace_extract_from_bitmap(trace_buffer_t *buf,
                                   const uint8_t *trace_bits,
                                   size_t bitmap_size);

/* Flush the trace buffer to /dev/shm/afl_dl_traces/<seed_id>.trace.
 * Writes compact uint16 edge stream. Writes output path into out_path (if non-NULL). */
int trace_flush(const trace_buffer_t *buf, char *out_path, size_t out_path_size);

/* Flush the trace buffer with fault metadata to /dev/shm/afl_dl_traces/<seed_id>.trace.
 * Writes 4-byte struct trace_step_record stream (DL-2). */
int trace_flush_with_metadata(const trace_buffer_t *buf,
                              uint8_t fault_flags,
                              char *out_path,
                              size_t out_path_size);

/* Release trace buffer memory */
void trace_free(trace_buffer_t *buf);

#endif /* TRACE_COLLECTOR_H */

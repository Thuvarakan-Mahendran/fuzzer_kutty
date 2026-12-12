/*
 * aggregator.h – Feedback Aggregator interface (Schema v3: ENV-2 + ENV-3 + ENV-4).
 *
 * Maintains a snapshot of the previous execution to compute deferred reward
 * R_{t-1}, project the AFL++ bitmap onto 128 coverage bits, track LAVA-M
 * non-crashing bug discoveries alongside saved crashes, and populate the 70-D
 * live PPO observation suffix (state[128:198]):
 *   - history[0..17]  (state[128:146]): Bounded operator usage EMA (18 ops)
 *   - history[18..35] (state[146:164]): Operator coverage-success EMA (18 ops)
 *   - history[36..53] (state[164:182]): Last confirmed executed operator one-hot
 *   - history[54..69] (state[182:198]): Real campaign & seed-local telemetry (16 slots)
 *
 * No AFL++ headers are required here so the aggregator remains standalone
 * unit-testable.
 */

#ifndef AGGREGATOR_H
#define AGGREGATOR_H

#include "protocol.h"
#include <stdint.h>
#include <stddef.h>

/* Live PPO state schema version (ENV-2 Step 3: bumped 2 -> 3 for 198-D / 18 ops) */
#define PPO_STATE_SCHEMA_VERSION 3

/* AFL++ standard bitmap size in bytes (64 KB = 65 536 bytes = 524 288 bits) */
#define AFL_BITMAP_BYTES 65536

/* Total PPO state and history suffix dimensions (128 + 70 = 198) */
#define PPO_COVERAGE_DIM 128
#define HISTORY_DIM      70
#define PPO_STATE_DIM    (PPO_COVERAGE_DIM + HISTORY_DIM)

/* Operator feature block geometry (ENV-2: 18 active operators) */
#define ACTIVE_OPERATORS      18
#define OPERATOR_BLOCK_SLOTS  18
#define TELEMETRY_SLOTS       16

/* Explicit feature group offsets within history[70] (ENV-2 Step 3) */
#define HIST_USAGE_OFFSET     0   /* state[128:146] */
#define HIST_SUCCESS_OFFSET   18  /* state[146:164] */
#define HIST_LAST_OP_OFFSET   36  /* state[164:182] */
#define HIST_TELEM_OFFSET     54  /* state[182:198] */

/* Bounded EMA decay factors */
#define USAGE_EMA_BETA        0.99f
#define SUCCESS_EMA_BETA      0.99f
#define TELEM_COV_EMA_BETA    0.99f
#define HISTORY_DECAY         USAGE_EMA_BETA

/* Telemetry slot indices within history[54..69] */
#define LIVE_TELEM_COV_DENSITY       0  /* Cumulative bitmap bit density [0..1]     */
#define LIVE_TELEM_RECENT_COV_GAIN   1  /* Last step delta_cov / 64.0 [0..1]        */
#define LIVE_TELEM_COV_GAIN_EMA      2  /* EMA of coverage-gaining steps [0..1]     */
#define LIVE_TELEM_NOVELTY_RATE      3  /* Cumulative novelty rate [0..1]           */
#define LIVE_TELEM_CRASH_COUNT_NORM  4  /* Saved crashes / 20.0 [0..1]              */
#define LIVE_TELEM_CRASH_RATE        5  /* Cumulative fault/crash step rate [0..1]  */
#define LIVE_TELEM_RECENT_REWARD     6  /* Clipped deferred_reward / 20.0 [-1..1]   */
#define LIVE_TELEM_EXECS_SINCE_COV   7  /* Stagnation: execs since cov / 1000 [0..1]*/
#define LIVE_TELEM_SEED_EXEC_PROG    8  /* Seed-local execs / 512.0 [0..1]          */
#define LIVE_TELEM_SEED_NOVELTY_RATE 9  /* Seed-local novelty rate [0..1]           */
#define LIVE_TELEM_QUEUE_DEPTH      10  /* Queued items / 1000.0 [0..1]             */
#define LIVE_TELEM_CYCLES_WO_FINDS  11  /* Cycles w/o finds / 20.0 [0..1]           */
#define LIVE_TELEM_HANG_COUNT_NORM  12  /* Saved hangs / 20.0 [0..1]                */
#define LIVE_TELEM_SEED_LEN_NORM    13  /* Current seed length / 4096.0 [0..1]      */
#define LIVE_TELEM_SEED_EXEC_US     14  /* Current seed exec_us / 10000.0 [0..1]    */
#define LIVE_TELEM_RESERVED         15  /* Explicitly reserved zero slot (0.0f)     */

#ifndef REWARD_USE_TIME_DECAY
#define REWARD_USE_TIME_DECAY 0
#endif

/* ENV-3 Step 6: Configurable fault reward mode */
typedef enum {
    AGG_REWARD_CRASH_ONLY        = 0, /* R = d_cov + 10*I_crash + I_novel           */
    AGG_REWARD_GENERALIZED_FAULT = 1  /* R = d_cov + 10*(I_crash || I_bug) + I_novel*/
} agg_reward_mode_t;

/*
 * Reward shaping (meta-learning extension, opt-in via FUZZ_REWARD_SHAPING=dense).
 * The base reward above is non-zero for <1% of executions once coverage
 * saturates, which leaves PPO with no learning signal. Dense shaping adds two
 * small partial-progress terms on top of the unchanged base reward:
 *   + SHAPING_W_HITCOUNT  if AFL++ queued the input although it found no new
 *                         edge (new hit-count bucket, AFL++'s own criterion)
 *   + SHAPING_W_LOCAL * min(local_new, SHAPING_LOCAL_CAP) / SHAPING_LOCAL_CAP
 *                         local_new = edges not yet seen by any mutant of the
 *                         current parent seed (and not globally new)
 */
typedef enum {
    AGG_SHAPING_NONE  = 0,
    AGG_SHAPING_DENSE = 1
} agg_shaping_t;

/*
 * Coverage term of the reward. AGG_COV_LINEAR is the original R = d_cov term:
 * one input reaching 60 new edges outweighs six crashes, and the reward has a
 * heavy tail that destabilises the critic. AGG_COV_LOG uses log2(1 + d_cov),
 * so one new edge still earns 1.0 but 100 new edges earn 6.66, below the
 * crash bonus. Selected with FUZZ_REWARD_COV=log|linear (default log).
 */
typedef enum {
    AGG_COV_LOG    = 0,
    AGG_COV_LINEAR = 1
} agg_cov_term_t;

/* Default weights = Experiment 2 (0.25 / 0.50). A 5-trial comparison with
 * 0.05 / 0.10 (phase 1 check, small seeds, target-only coverage) found no
 * difference on Modbus or UART; the stalls first blamed on shaping were caused
 * by the all-zero seed. Override with FUZZ_SHAPING_W_HITCOUNT / _LOCAL. */
#define SHAPING_W_HITCOUNT  0.25f
#define SHAPING_W_LOCAL     0.50f
#define SHAPING_W_HITCOUNT_EXP2  0.25f
#define SHAPING_W_LOCAL_EXP2     0.50f
#define SHAPING_LOCAL_CAP   4u

/* -------------------------------------------------------------------------
 * afl_snapshot_t – Decoupled abstraction of one point-in-time AFL++ state.
 * ------------------------------------------------------------------------- */
typedef struct {
    const uint8_t *trace_bits;      /* Pointer to AFL++ SHM coverage bitmap     */
    size_t         bitmap_size;     /* Actual bitmap size in bytes (<=65536)    */
    uint64_t       saved_crashes;   /* afl->saved_crashes at snapshot time      */
    uint64_t       saved_hangs;     /* afl->saved_hangs at snapshot time        */
    uint32_t       current_entry;   /* afl->current_entry (seed queue index)    */
    uint32_t       queued_items;    /* afl->queued_items (0 if unavailable)     */
    uint64_t       cycles_wo_finds; /* afl->cycles_wo_finds (0 if unavailable)  */
    uint32_t       cur_seed_len;    /* queue_cur->len in bytes (0 if unavail.)  */
    uint64_t       cur_seed_exec_us;/* queue_cur->exec_us in us (0 if unavail.) */
    uint8_t        found_new_bug;   /* 1 if execution discovered a new bug ID   */
    uint8_t        trace_foreign;   /* 1 if AFL++ ran its own executions (trim,
                                       calibration of the next seed) after our
                                       mutant: trace_bits is not our mutant's  */
} afl_snapshot_t;

/* -------------------------------------------------------------------------
 * aggregator_t – Persistent aggregator state between executions.
 * ------------------------------------------------------------------------- */
typedef struct {
    uint8_t  prev_bitmap[AFL_BITMAP_BYTES];   /* Bitmap at last snapshot          */
    uint8_t  global_bitmap[AFL_BITMAP_BYTES]; /* Running OR of all seen edges     */
    uint64_t prev_crashes;                    /* Crash count at last snapshot     */
    uint64_t prev_hangs;                      /* Hang count at last snapshot      */
    uint32_t prev_entry;                      /* Queue index at last snapshot     */
    float    history[HISTORY_DIM];            /* 70-D structured PPO blocks       */
    uint64_t total_execs;                     /* Monotonic snapshot counter       */
    uint32_t last_delta_cov;                  /* Coverage delta from last step    */
    uint8_t  last_found_crash;                /* 1 if last step saved new crash   */
    uint8_t  last_found_new_bug;              /* 1 if last step hit new bug ID    */
    uint8_t  last_found_fault;                /* last_found_crash || new_bug      */
    uint8_t  last_entry_changed;              /* 1 if seed changed on last step   */
    uint32_t last_fuzzed_entry;               /* Seed queue index that ran        */
    uint8_t  reward_mode;                     /* agg_reward_mode_t                */

    /* Per-operator & campaign telemetry tracking (18 operators + ENV-4 counters) */
    uint64_t op_exec_counts[OPERATOR_BLOCK_SLOTS];
    uint64_t op_success_counts[OPERATOR_BLOCK_SLOTS];
    uint64_t op_bug_counts[OPERATOR_BLOCK_SLOTS];
    uint64_t completed_op_execs;              /* Total mutated execs (ENV-4)      */
    uint64_t novel_op_execs;                  /* Productive mutated execs (ENV-4) */
    uint64_t crash_op_execs;                  /* Confirmed execs with saved crash */
    uint64_t new_bug_op_execs;                /* Confirmed execs with new bug ID  */
    uint64_t fault_op_execs;                  /* Confirmed execs with crash||bug  */
    uint64_t global_edges_count;              /* Cumulative set bits in global map*/
    uint64_t execs_since_cov;                 /* Execs since last delta_cov > 0   */
    uint64_t seed_execs;                      /* Confirmed execs on current seed  */
    uint64_t seed_novel_execs;                /* Coverage-gaining execs on seed   */
    float    cov_gain_ema;                    /* Bounded EMA of step novelty      */
    uint16_t last_executed_op;                /* Last confirmed operator ID       */
    uint8_t  has_completed_op;                /* 1 once >= 1 op finished          */

    /* Dense reward shaping (agg_shaping_t) */
    uint8_t  shaping;                         /* agg_shaping_t                    */
    uint32_t prev_queued;                     /* afl->queued_items at last snap   */
    uint32_t last_local_new;                  /* Seed-local new edges last step   */
    uint8_t  last_hitcount_novel;             /* Queued without a new edge        */
    uint64_t shaped_reward_execs;             /* Execs with shaping reward > 0    */
    uint64_t nonzero_reward_execs;            /* Execs with total reward != 0     */
    uint64_t simplified_map_execs;            /* Crash/timeout maps not counted   */
    uint8_t  seed_seen[AFL_BITMAP_BYTES];     /* Edges hit by current seed's mutants */
    uint8_t  seed_baseline_pending;           /* seed_seen not yet filled for the
                                                 current parent seed            */
    uint8_t  cov_term;                        /* agg_cov_term_t                  */
    float    w_hitcount;                      /* Shaping weight: hit-count bucket */
    float    w_local;                         /* Shaping weight: seed-local edges */
    uint64_t foreign_trace_execs;             /* Steps whose trace was not ours  */
} aggregator_t;

void agg_init(aggregator_t *agg);

void agg_set_reward_mode(aggregator_t *agg, agg_reward_mode_t mode);
void agg_set_shaping(aggregator_t *agg, agg_shaping_t shaping);
void agg_set_cov_term(aggregator_t *agg, agg_cov_term_t term);
void agg_set_shaping_weights(aggregator_t *agg, float w_hitcount, float w_local);

void agg_fold_bitmap(const uint8_t *trace_bits, size_t size,
                     uint8_t out_cov[16]);

float agg_compute_reward(aggregator_t *agg, const afl_snapshot_t *snap);

void agg_update_history(aggregator_t *agg, uint16_t executed_op);

void agg_update_telemetry(aggregator_t *agg, const afl_snapshot_t *snap,
                          float deferred_reward);

void agg_build_mut_request(aggregator_t *agg, const afl_snapshot_t *snap,
                            float deferred_reward,
                            struct mut_request_msg *out_msg);

#endif /* AGGREGATOR_H */

/*
 * aggregator.c – Feedback Aggregator implementation (Schema v3: ENV-2 + ENV-3 + ENV-4).
 *
 * Implements snapshot diffing, 128-bit bitmap projection, deferred reward
 * computation (supporting both crash_only and generalized_fault modes), and
 * the 70-D PPO state suffix:
 *   [0..17]  bounded operator usage EMA       (18 active operators)
 *   [18..35] operator coverage-success EMA    (18 active operators)
 *   [36..53] last confirmed operator one-hot  (18 active operators)
 *   [54..69] real campaign & seed telemetry   (15 metrics + 1 reserved)
 */

#include "aggregator.h"

#include <string.h>
#include <math.h>

#ifndef M_E
#  define M_E 2.71828182845904523536
#endif

#define LAMBDA_CRASH   10.0f
#define LAMBDA_NOVELTY  1.0f

static float clamp_unit(float x)
{
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

static float clamp_signed_unit(float x)
{
    if (x < -1.0f) return -1.0f;
    if (x >  1.0f) return  1.0f;
    return x;
}

void agg_init(aggregator_t *agg)
{
    if (!agg)
        return;
    memset(agg, 0, sizeof(aggregator_t));
    agg->reward_mode = (uint8_t)AGG_REWARD_CRASH_ONLY;
    agg->w_hitcount  = SHAPING_W_HITCOUNT;
    agg->w_local     = SHAPING_W_LOCAL;
}

void agg_set_shaping_weights(aggregator_t *agg, float w_hitcount, float w_local)
{
    if (!agg)
        return;
    agg->w_hitcount = (w_hitcount > 0.0f) ? w_hitcount : 0.0f;
    agg->w_local    = (w_local    > 0.0f) ? w_local    : 0.0f;
}

void agg_set_shaping(aggregator_t *agg, agg_shaping_t shaping)
{
    if (!agg)
        return;
    agg->shaping = (shaping == AGG_SHAPING_DENSE) ? (uint8_t)AGG_SHAPING_DENSE
                                                  : (uint8_t)AGG_SHAPING_NONE;
    /* The first parent seed also needs a baseline before local novelty counts */
    agg->seed_baseline_pending = (agg->shaping == (uint8_t)AGG_SHAPING_DENSE) ? 1u : 0u;
}

void agg_set_cov_term(aggregator_t *agg, agg_cov_term_t term)
{
    if (!agg)
        return;
    agg->cov_term = (term == AGG_COV_LINEAR) ? (uint8_t)AGG_COV_LINEAR
                                             : (uint8_t)AGG_COV_LOG;
}

void agg_set_reward_mode(aggregator_t *agg, agg_reward_mode_t mode)
{
    if (!agg)
        return;
    agg->reward_mode = (mode == AGG_REWARD_GENERALIZED_FAULT)
                       ? (uint8_t)AGG_REWARD_GENERALIZED_FAULT
                       : (uint8_t)AGG_REWARD_CRASH_ONLY;
}

void agg_fold_bitmap(const uint8_t *trace_bits, size_t size,
                     uint8_t out_cov[16])
{
    memset(out_cov, 0, 16);
    if (!trace_bits || size == 0)
        return;

    for (size_t i = 0; i < size; i++) {
        if (trace_bits[i]) {
            uint8_t bit_idx = (uint8_t)(i % 128);
            out_cov[bit_idx >> 3] |= (uint8_t)(1u << (bit_idx & 7u));
        }
    }
}

float agg_compute_reward(aggregator_t *agg, const afl_snapshot_t *snap)
{
    if (!agg)
        return 0.0f;

    uint32_t delta_cov = 0;
    uint32_t local_new = 0;

    /* Evaluate crash, new-bug, entry change, and fuzzed seed ID BEFORE baseline update */
    uint8_t crash_occurred = (snap && snap->saved_crashes > agg->prev_crashes) ? 1u : 0u;
    uint8_t bug_occurred   = (snap && snap->found_new_bug) ? 1u : 0u;
    uint8_t fault_occurred = (crash_occurred || bug_occurred) ? 1u : 0u;
    uint8_t entry_changed  = (agg->total_execs > 0 && snap &&
                              snap->current_entry != agg->prev_entry) ? 1u : 0u;
    uint32_t fuzzed_entry  = (agg->total_execs == 0 && snap)
                             ? snap->current_entry
                             : agg->prev_entry;

    /* On a crashing or timed-out execution AFL++ runs simplify_trace() on the
     * shared map before we read it: every byte becomes 0x01 (not hit) or 0x80
     * (hit), and every all-zero word becomes 0x0101010101010101. Read as a trace
     * it looks like ~65k new edges and marks bit 0x01 of every byte as seen for
     * the rest of the campaign. A real trace is sparse and always has all-zero
     * words; a simplified one never does. Skip the coverage term for such maps. */
    uint8_t simplified_map = 0;
    if (snap && snap->trace_bits) {
        const uint64_t *cur64 = (const uint64_t *)snap->trace_bits;
        size_t words = (snap->bitmap_size < AFL_BITMAP_BYTES)
                       ? snap->bitmap_size / 8
                       : AFL_BITMAP_BYTES / 8;
        simplified_map = (words > 0) ? 1u : 0u;
        for (size_t i = 0; i < words; i++) {
            if (!cur64[i]) { simplified_map = 0; break; }
        }
        if (simplified_map)
            agg->simplified_map_execs++;
    }

    /* The map was produced by AFL++'s own executions of the next seed (trim or
     * calibration), not by our mutant: crediting it would reward the previous
     * operator for edges it did not reach. Crash and queue counters are still
     * attributable (trim and calibration never save crashes or queue inputs). */
    uint8_t foreign = (snap && snap->trace_foreign) ? 1u : 0u;
    if (foreign)
        agg->foreign_trace_execs++;

    /* Seed-local novelty is measured against the edges of the current parent
     * seed's earlier mutants. Right after a seed switch that set is empty, and
     * counting every edge as locally new paid +0.5 to the first mutant of each
     * seed whatever it did. The first trace of a new parent only fills the set. */
    uint8_t count_local = (agg->shaping == (uint8_t)AGG_SHAPING_DENSE &&
                           !foreign && !agg->seed_baseline_pending) ? 1u : 0u;

    if (snap && snap->trace_bits && !simplified_map && !foreign) {
        uint64_t *global64    = (uint64_t *)agg->global_bitmap;
        const uint64_t *cur64 = (const uint64_t *)snap->trace_bits;
        size_t words = (snap->bitmap_size < AFL_BITMAP_BYTES)
                       ? snap->bitmap_size / 8
                       : AFL_BITMAP_BYTES / 8;

        for (size_t i = 0; i < words; i++) {
            uint64_t cur_word = cur64[i];
            if (!cur_word)
                continue;

            uint64_t novel = cur_word & (~global64[i]);

            if (count_local) {
                /* Seed-local novelty, per edge (byte), excluding globally new edges */
                const uint8_t *cb = (const uint8_t *)&cur64[i];
                const uint8_t *gb = (const uint8_t *)&global64[i];
                uint8_t *sb = &agg->seed_seen[i * 8];
                for (int b = 0; b < 8; b++) {
                    if (cb[b] && !sb[b]) {
                        sb[b] = 1;
                        if (gb[b])
                            local_new++;
                    }
                }
            }

            if (novel) {
                delta_cov += (uint32_t)__builtin_popcountll(novel);
                global64[i] |= novel;
            }
        }
    }

    /* AFL++ queued the input but it reached no new edge: new hit-count bucket */
    uint8_t hitcount_novel = (snap && agg->total_execs > 0 &&
                              snap->queued_items > agg->prev_queued &&
                              delta_cov == 0) ? 1u : 0u;

    agg->total_execs++;
    agg->global_edges_count += (uint64_t)delta_cov;
    agg->last_delta_cov      = delta_cov;
    agg->last_found_crash    = crash_occurred;
    agg->last_found_new_bug  = bug_occurred;
    agg->last_found_fault    = fault_occurred;
    agg->last_entry_changed  = entry_changed;
    agg->last_fuzzed_entry   = fuzzed_entry;

    if (delta_cov > 0) {
        agg->execs_since_cov = 0;
    } else {
        agg->execs_since_cov++;
    }

    agg->cov_gain_ema = TELEM_COV_EMA_BETA * agg->cov_gain_ema
                        + (1.0f - TELEM_COV_EMA_BETA) * (delta_cov > 0 ? 1.0f : 0.0f);

    if (entry_changed) {
        agg->seed_execs       = 0;
        agg->seed_novel_execs = 0;
        /* The next executions mutate a different parent: restart local novelty */
        if (agg->shaping == (uint8_t)AGG_SHAPING_DENSE) {
            memset(agg->seed_seen, 0, sizeof(agg->seed_seen));
            agg->seed_baseline_pending = 1u;
        }
    }

    /* Fill the new parent's baseline from the first usable trace: a foreign
     * trace at the switch is AFL++ running the new seed itself (the best
     * baseline); otherwise the first mutant of the new seed. */
    if (agg->shaping == (uint8_t)AGG_SHAPING_DENSE && agg->seed_baseline_pending &&
        snap && snap->trace_bits && !simplified_map &&
        (foreign || !entry_changed)) {
        size_t n = (snap->bitmap_size < AFL_BITMAP_BYTES)
                   ? snap->bitmap_size : AFL_BITMAP_BYTES;
        for (size_t i = 0; i < n; i++)
            if (snap->trace_bits[i])
                agg->seed_seen[i] = 1;
        agg->seed_baseline_pending = 0u;
    }

#if REWARD_USE_TIME_DECAY
    float norm_cov = (float)delta_cov
                     / logf((float)(M_E + (double)agg->total_execs));
#else
    float norm_cov = (agg->cov_term == (uint8_t)AGG_COV_LINEAR)
                     ? (float)delta_cov
                     : log2f(1.0f + (float)delta_cov);
#endif

    /* ENV-3 Step 6: Award at most one +10.0 fault bonus per execution.
     * crash_only mode credits I_crash; generalized_fault credits I_crash || I_bug. */
    float i_fault = (agg->reward_mode == (uint8_t)AGG_REWARD_GENERALIZED_FAULT)
                    ? (fault_occurred ? 1.0f : 0.0f)
                    : (crash_occurred ? 1.0f : 0.0f);
    float i_novel = (delta_cov > 0) ? 1.0f : 0.0f;

    float reward = norm_cov
                   + LAMBDA_CRASH   * i_fault
                   + LAMBDA_NOVELTY * i_novel;

    float shaped = 0.0f;
    if (agg->shaping == (uint8_t)AGG_SHAPING_DENSE) {
        uint32_t capped = (local_new < SHAPING_LOCAL_CAP) ? local_new : SHAPING_LOCAL_CAP;
        shaped = agg->w_hitcount * (float)hitcount_novel
                 + agg->w_local * (float)capped / (float)SHAPING_LOCAL_CAP;
        reward += shaped;
    }
    agg->last_local_new      = local_new;
    agg->last_hitcount_novel = hitcount_novel;
    if (shaped > 0.0f)
        agg->shaped_reward_execs++;
    if (reward != 0.0f)
        agg->nonzero_reward_execs++;

    if (snap && snap->trace_bits && !simplified_map && !foreign) {
        size_t copy_bytes = (snap->bitmap_size < AFL_BITMAP_BYTES)
                            ? snap->bitmap_size : AFL_BITMAP_BYTES;
        memcpy(agg->prev_bitmap, snap->trace_bits, copy_bytes);
    }
    if (snap) {
        agg->prev_crashes = snap->saved_crashes;
        agg->prev_hangs   = snap->saved_hangs;
        agg->prev_entry   = snap->current_entry;
        agg->prev_queued  = snap->queued_items;
    }

    return reward;
}

void agg_update_history(aggregator_t *agg, uint16_t executed_op)
{
    if (!agg || executed_op >= ACTIVE_OPERATORS)
        return;

    /* 1. Bounded operator usage EMA across all 18 active operators [0..17] */
    for (uint16_t i = 0; i < ACTIVE_OPERATORS; i++) {
        float ind = (i == executed_op) ? 1.0f : 0.0f;
        agg->history[HIST_USAGE_OFFSET + i] =
            USAGE_EMA_BETA * agg->history[HIST_USAGE_OFFSET + i]
            + (1.0f - USAGE_EMA_BETA) * ind;
    }

    /* 2. Per-operator coverage-success EMA [18..35] */
    float success = (agg->last_delta_cov > 0) ? 1.0f : 0.0f;
    agg->op_exec_counts[executed_op]++;
    if (agg->last_delta_cov > 0)
        agg->op_success_counts[executed_op]++;
    if (agg->last_found_new_bug)
        agg->op_bug_counts[executed_op]++;

    agg->history[HIST_SUCCESS_OFFSET + executed_op] =
        SUCCESS_EMA_BETA * agg->history[HIST_SUCCESS_OFFSET + executed_op]
        + (1.0f - SUCCESS_EMA_BETA) * success;

    /* 3. Last confirmed executed operator one-hot encoding [36..53] */
    memset(&agg->history[HIST_LAST_OP_OFFSET], 0, OPERATOR_BLOCK_SLOTS * sizeof(float));
    agg->history[HIST_LAST_OP_OFFSET + executed_op] = 1.0f;

    agg->last_executed_op = executed_op;
    agg->has_completed_op = 1u;

    /* Global & seed-local operator outcome counters (ENV-4 & ENV-3) */
    agg->completed_op_execs++;
    if (agg->last_delta_cov > 0)
        agg->novel_op_execs++;
    if (agg->last_found_crash)
        agg->crash_op_execs++;
    if (agg->last_found_new_bug)
        agg->new_bug_op_execs++;
    if (agg->last_found_fault)
        agg->fault_op_execs++;

    if (!agg->last_entry_changed) {
        agg->seed_execs++;
        if (agg->last_delta_cov > 0)
            agg->seed_novel_execs++;
    }
}

void agg_update_telemetry(aggregator_t *agg, const afl_snapshot_t *snap,
                          float deferred_reward)
{
    if (!agg)
        return;

    float *t = &agg->history[HIST_TELEM_OFFSET];
    memset(t, 0, TELEMETRY_SLOTS * sizeof(float));

    size_t eff_bytes = (snap && snap->bitmap_size > 0 && snap->bitmap_size <= AFL_BITMAP_BYTES)
                       ? snap->bitmap_size
                       : AFL_BITMAP_BYTES;
    float total_bits_cap = (float)(eff_bytes * 8u);
    float op_denom       = (agg->completed_op_execs > 0)
                           ? (float)agg->completed_op_execs
                           : (agg->total_execs > 0 ? (float)agg->total_execs : 1.0f);

    uint64_t fault_steps = (agg->reward_mode == (uint8_t)AGG_REWARD_GENERALIZED_FAULT)
                           ? agg->fault_op_execs
                           : agg->crash_op_execs;

    t[LIVE_TELEM_COV_DENSITY]       = clamp_unit((float)agg->global_edges_count / total_bits_cap);
    t[LIVE_TELEM_RECENT_COV_GAIN]   = clamp_unit((float)agg->last_delta_cov / 64.0f);
    t[LIVE_TELEM_COV_GAIN_EMA]      = clamp_unit(agg->cov_gain_ema);
    t[LIVE_TELEM_NOVELTY_RATE]      = clamp_unit((float)agg->novel_op_execs / op_denom);
    t[LIVE_TELEM_CRASH_COUNT_NORM]  = clamp_unit((float)(snap ? snap->saved_crashes : agg->prev_crashes) / 20.0f);
    t[LIVE_TELEM_CRASH_RATE]        = clamp_unit((float)fault_steps / op_denom);
    t[LIVE_TELEM_RECENT_REWARD]     = clamp_signed_unit(deferred_reward / 20.0f);
    t[LIVE_TELEM_EXECS_SINCE_COV]   = clamp_unit((float)agg->execs_since_cov / 1000.0f);
    t[LIVE_TELEM_SEED_EXEC_PROG]    = clamp_unit((float)agg->seed_execs / 512.0f);
    t[LIVE_TELEM_SEED_NOVELTY_RATE] = (agg->seed_execs > 0)
                                      ? clamp_unit((float)agg->seed_novel_execs / (float)agg->seed_execs)
                                      : 0.0f;

    if (snap) {
        t[LIVE_TELEM_QUEUE_DEPTH]     = clamp_unit((float)snap->queued_items / 1000.0f);
        t[LIVE_TELEM_CYCLES_WO_FINDS] = clamp_unit((float)snap->cycles_wo_finds / 20.0f);
        t[LIVE_TELEM_HANG_COUNT_NORM] = clamp_unit((float)snap->saved_hangs / 20.0f);
        t[LIVE_TELEM_SEED_LEN_NORM]   = clamp_unit((float)snap->cur_seed_len / 4096.0f);
        t[LIVE_TELEM_SEED_EXEC_US]    = clamp_unit((float)snap->cur_seed_exec_us / 10000.0f);
    }

    t[LIVE_TELEM_RESERVED] = 0.0f;
}

void agg_build_mut_request(aggregator_t *agg, const afl_snapshot_t *snap,
                            float deferred_reward,
                            struct mut_request_msg *out_msg)
{
    if (!agg || !out_msg)
        return;

    agg_update_telemetry(agg, snap, deferred_reward);

    out_msg->type              = MSG_MUT_REQ;
    out_msg->deferred_reward   = deferred_reward;
    out_msg->queue_cur_changed = (agg->last_entry_changed ||
                                  (snap && snap->current_entry != agg->prev_entry))
                                 ? 1u : 0u;
    out_msg->delta_edges       = agg->last_delta_cov;
    out_msg->found_crash       = agg->last_found_crash;
    out_msg->found_new_bug     = agg->last_found_new_bug;

    if (snap && snap->trace_bits)
        agg_fold_bitmap(snap->trace_bits, snap->bitmap_size,
                        out_msg->coverage_vec);
    else
        memset(out_msg->coverage_vec, 0, sizeof(out_msg->coverage_vec));

    memcpy(out_msg->history_vec, agg->history,
           HISTORY_DIM * sizeof(float));
}

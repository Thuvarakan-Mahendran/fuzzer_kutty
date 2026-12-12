/*
 * tests/test_aggregator.c – Synthetic out-of-band unit tests for the
 *                            Feedback Aggregator submodule.
 *
 * Compile and run independently (no AFL++ required):
 *   make test_agg && ./test_agg
 *
 * Tests:
 *   T1: Zero bitmap → zero delta coverage → novelty=0 → reward=0
 *   T2: New edges + crash → reward >= LAMBDA_CRASH + LAMBDA_NOVELTY
 *   T3: bitmap fold output is non-zero when active edges present
 *   T4: Consecutive calls use correct baseline (no double-counting)
 *   T5: History vector decays and accumulates correctly
 *   T6: agg_build_mut_request populates all fields correctly
 */

#include "../aggregator.h"
#include "../operators.h"
#include "../mutator.h"

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/stat.h>

/* ---- Helpers ---------------------------------------------------------- */

#define PASS(name) do { printf("[PASS] %s\n", (name)); } while (0)
#define FAIL(name, msg) do { \
    fprintf(stderr, "[FAIL] %s: %s\n", (name), (msg)); \
    return 1; \
} while (0)

static int floats_close(float a, float b, float eps)
{
    float diff = a - b;
    return (diff < eps && diff > -eps);
}

/* ---- Test 1: Zero bitmap reward --------------------------------------- */

static int test_zero_reward(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t zero_bitmap[AFL_BITMAP_BYTES];
    memset(zero_bitmap, 0, sizeof(zero_bitmap));

    afl_snapshot_t snap = {
        .trace_bits    = zero_bitmap,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
        .saved_hangs   = 0,
        .current_entry = 0,
    };

    float r = agg_compute_reward(&agg, &snap);

    /* No coverage, no crash, no novelty → R should be 0 */
    if (!floats_close(r, 0.0f, 1e-5f))
        FAIL("test_zero_reward", "Expected reward=0 for zero bitmap");

    PASS("test_zero_reward");
    return 0;
}

/* ---- Test 2: Crash + novelty reward ----------------------------------- */

static int test_crash_novelty_reward(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Step 0: prime the baseline with the zero bitmap */
    uint8_t bitmap_t0[AFL_BITMAP_BYTES];
    memset(bitmap_t0, 0, sizeof(bitmap_t0));
    afl_snapshot_t snap0 = {
        .trace_bits    = bitmap_t0,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
    };
    agg_compute_reward(&agg, &snap0);

    /* Step 1: 5 new edges + crash */
    uint8_t bitmap_t1[AFL_BITMAP_BYTES];
    memset(bitmap_t1, 0, sizeof(bitmap_t1));
    for (int i = 0; i < 5; i++)
        bitmap_t1[i * 100] = 1;   /* 5 non-zero bytes at offsets 0,100,...400 */

    afl_snapshot_t snap1 = {
        .trace_bits    = bitmap_t1,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,        /* New crash detected */
        .saved_hangs   = 0,
        .current_entry = 0,
    };

    float r1 = agg_compute_reward(&agg, &snap1);

    /* R >= LAMBDA_CRASH(10) + LAMBDA_NOVELTY(1) = 11, plus norm_cov >= 0 */
    if (r1 < 11.0f)
        FAIL("test_crash_novelty_reward",
             "Expected reward >= 11.0 (crash=10 + novelty=1)");

    PASS("test_crash_novelty_reward");
    return 0;
}

/* ---- Test 3: Bitmap fold non-zero ------------------------------------- */

static int test_fold_nonzero(void)
{
    uint8_t bitmap[AFL_BITMAP_BYTES];
    memset(bitmap, 0, sizeof(bitmap));
    bitmap[0]   = 1;    /* Bit 0 → bin 0 → out_cov[0] bit 0 */
    bitmap[100] = 1;    /* Bit 100 → bin 100 → out_cov[12] bit 4 */
    bitmap[127] = 1;    /* Bit 127 → bin 127 → out_cov[15] bit 7 */

    uint8_t folded[16];
    agg_fold_bitmap(bitmap, AFL_BITMAP_BYTES, folded);

    /* At least some folded bits must be set */
    int any_set = 0;
    for (int i = 0; i < 16; i++)
        if (folded[i]) any_set = 1;

    if (!any_set)
        FAIL("test_fold_nonzero", "Expected non-zero folded output");

    /* Byte 0 must have bit 0 set (bitmap[0]=1 → index 0 % 128 = 0) */
    if (!(folded[0] & 0x01))
        FAIL("test_fold_nonzero", "Bit 0 not set in folded[0]");

    PASS("test_fold_nonzero");
    return 0;
}

/* ---- Test 4: No double-counting across consecutive calls -------------- */

static int test_no_double_count(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[42] = 1;   /* One new edge in step 1 */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES };

    agg_compute_reward(&agg, &s0);
    float r1 = agg_compute_reward(&agg, &s1);  /* 1 new edge */
    float r2 = agg_compute_reward(&agg, &s1);  /* Same bitmap again → 0 new */

    if (r2 >= r1 && r2 > 0.01f)
        FAIL("test_no_double_count",
             "Second call with same bitmap should not produce novelty reward");

    PASS("test_no_double_count");
    return 0;
}

/* ---- Test 5: History decay -------------------------------------------- */

static int test_history_decay(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Credit operator 3 once */
    agg_update_history(&agg, 3);
    float after_first = agg.history[3];

    /* Decay once without crediting */
    agg_update_history(&agg, 0);   /* Credits op 0, decays all */
    float after_decay = agg.history[3];

    if (after_first <= 0.0f)
        FAIL("test_history_decay", "History[3] should be > 0 after credit");

    if (after_decay >= after_first)
        FAIL("test_history_decay", "History[3] should decay after next call");

    /* Op 0 should now be > 0 */
    if (agg.history[0] <= 0.0f)
        FAIL("test_history_decay", "History[0] should be > 0 after credit");

    PASS("test_history_decay");
    return 0;
}

/* ---- Test 6: agg_build_mut_request fields ----------------------------- */

static int test_build_mut_request(void)
{
    aggregator_t agg;
    agg_init(&agg);

    /* Prime baseline */
    uint8_t bm0[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES,
                           .current_entry = 0 };
    agg_compute_reward(&agg, &s0);

    /* Build request for a new snapshot */
    uint8_t bm1[AFL_BITMAP_BYTES];
    memset(bm1, 0, sizeof(bm1));
    bm1[10] = 1;
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES,
                           .current_entry = 5 };

    struct mut_request_msg msg;
    memset(&msg, 0, sizeof(msg));
    agg_build_mut_request(&agg, &s1, 1.0f, &msg);

    if (msg.type != MSG_MUT_REQ)
        FAIL("test_build_mut_request", "msg.type != MSG_MUT_REQ");

    if (msg.deferred_reward != 1.0f)
        FAIL("test_build_mut_request", "deferred_reward mismatch");

    /* current_entry changed from 0 → 5, so queue_cur_changed must be 1 */
    if (msg.queue_cur_changed != 1)
        FAIL("test_build_mut_request", "queue_cur_changed should be 1");

    /* coverage_vec must have at least one non-zero byte */
    int cov_set = 0;
    for (int i = 0; i < 16; i++) if (msg.coverage_vec[i]) cov_set = 1;
    if (!cov_set)
        FAIL("test_build_mut_request", "coverage_vec is all zero unexpectedly");

    PASS("test_build_mut_request");
    return 0;
}

/* ---- Test 7: REW-2 Global coverage prevents alternating path churn ---- */

static int test_rew2_alternating_paths(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t pathA[AFL_BITMAP_BYTES], pathB[AFL_BITMAP_BYTES];
    memset(pathA, 0, sizeof(pathA));
    memset(pathB, 0, sizeof(pathB));
    pathA[100] = 1;  /* Path A covers edge 100 */
    pathB[200] = 1;  /* Path B covers edge 200 */

    afl_snapshot_t sA = { .trace_bits = pathA, .bitmap_size = AFL_BITMAP_BYTES };
    afl_snapshot_t sB = { .trace_bits = pathB, .bitmap_size = AFL_BITMAP_BYTES };

    /* Exec 1: Path A (first time) -> should get novelty reward */
    float r1 = agg_compute_reward(&agg, &sA);
    if (r1 <= 0.0f || agg.last_delta_cov != 1)
        FAIL("test_rew2_alternating_paths", "Exec 1 (Path A) should have delta_cov=1");

    /* Exec 2: Path B (first time) -> should get novelty reward */
    float r2 = agg_compute_reward(&agg, &sB);
    if (r2 <= 0.0f || agg.last_delta_cov != 1)
        FAIL("test_rew2_alternating_paths", "Exec 2 (Path B) should have delta_cov=1");

    /* Exec 3: Path A again -> ALREADY in global_bitmap, must produce 0 novelty! */
    float r3 = agg_compute_reward(&agg, &sA);
    if (agg.last_delta_cov != 0 || !floats_close(r3, 0.0f, 1e-5f))
        FAIL("test_rew2_alternating_paths",
             "Exec 3 (Path A repeat) must yield delta_cov=0 and reward=0 (REW-2)");

    /* Exec 4: Path B again -> ALREADY in global_bitmap, must produce 0 novelty! */
    float r4 = agg_compute_reward(&agg, &sB);
    if (agg.last_delta_cov != 0 || !floats_close(r4, 0.0f, 1e-5f))
        FAIL("test_rew2_alternating_paths",
             "Exec 4 (Path B repeat) must yield delta_cov=0 and reward=0 (REW-2)");

    PASS("test_rew2_alternating_paths");
    return 0;
}

/* ---- Test 8: REW-4 State decoupling & seed transition attribution ------ */

static int test_rew4_state_decoupling(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm[AFL_BITMAP_BYTES];
    memset(bm, 0, sizeof(bm));

    /* Step 1: Normal execution of Seed 0 */
    afl_snapshot_t s1 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 0,
        .current_entry = 0,
    };
    float r1 = agg_compute_reward(&agg, &s1);
    (void)r1;
    if (agg.last_fuzzed_entry != 0 || agg.last_entry_changed != 0 || agg.last_found_crash != 0)
        FAIL("test_rew4_state_decoupling", "Step 1: Expected fuzzed_entry=0, changed=0, crash=0");

    struct mut_request_msg m1;
    agg_build_mut_request(&agg, &s1, 0.0f, &m1);
    if (m1.queue_cur_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 1: queue_cur_changed should be 0");

    /* Step 2: Seed 0 execution triggers a crash */
    afl_snapshot_t s2 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 0,
    };
    agg_compute_reward(&agg, &s2);
    if (agg.last_found_crash != 1)
        FAIL("test_rew4_state_decoupling", "Step 2: last_found_crash should be 1 (REW-4)");
    if (agg.last_fuzzed_entry != 0)
        FAIL("test_rew4_state_decoupling", "Step 2: last_fuzzed_entry should be 0");

    /* Step 3: AFL++ switches to Seed 1 */
    afl_snapshot_t s3 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 1,
    };
    agg_compute_reward(&agg, &s3);
    if (agg.last_fuzzed_entry != 0)
        FAIL("test_rew4_state_decoupling", "Step 3: last_fuzzed_entry must attribute to Seed 0 (REW-4)");
    if (agg.last_entry_changed != 1)
        FAIL("test_rew4_state_decoupling", "Step 3: last_entry_changed should be 1 (REW-4)");

    struct mut_request_msg m3;
    agg_build_mut_request(&agg, &s3, 0.0f, &m3);
    if (m3.queue_cur_changed != 1)
        FAIL("test_rew4_state_decoupling", "Step 3: queue_cur_changed must be 1 for PPO done flag (REW-4)");

    /* Step 4: Continued execution on Seed 1 */
    afl_snapshot_t s4 = {
        .trace_bits    = bm,
        .bitmap_size   = AFL_BITMAP_BYTES,
        .saved_crashes = 1,
        .current_entry = 1,
    };
    agg_compute_reward(&agg, &s4);
    if (agg.last_fuzzed_entry != 1)
        FAIL("test_rew4_state_decoupling", "Step 4: last_fuzzed_entry must be Seed 1");
    if (agg.last_entry_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 4: last_entry_changed should be 0");

    struct mut_request_msg m4;
    agg_build_mut_request(&agg, &s4, 0.0f, &m4);
    if (m4.queue_cur_changed != 0)
        FAIL("test_rew4_state_decoupling", "Step 4: queue_cur_changed should be 0");

    PASS("test_rew4_state_decoupling");
    return 0;
}

/* ---- Test 9: DOC-1 Enriched 64-D operator blocks & reserved slots ----- */

static int test_doc1_enriched_state_blocks(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[50] = 1; /* 1 new bit */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES, .current_entry = 0 };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES, .current_entry = 0 };

    /* Step 0 (dry-run before any operator completed): last-op block must be all-zero */
    float r0 = agg_compute_reward(&agg, &s0);
    struct mut_request_msg m0;
    agg_build_mut_request(&agg, &s0, r0, &m0);
    for (int i = 0; i < OPERATOR_BLOCK_SLOTS; i++) {
        if (m0.history_vec[HIST_LAST_OP_OFFSET + i] != 0.0f)
            FAIL("test_doc1_enriched_state_blocks", "Initial last-op slice must be all-zero");
    }

    /* Step 1: Operator 17 (OP_INTERESTING_32) executes and discovers new coverage (bm1) */
    float r1 = agg_compute_reward(&agg, &s1);
    (void)r1;
    agg_update_history(&agg, 17);
    if (!floats_close(agg.history[HIST_USAGE_OFFSET + 17], 1.0f - USAGE_EMA_BETA, 1e-6f))
        FAIL("test_doc1_enriched_state_blocks", "Bounded usage EMA mismatch after op 17");
    if (!floats_close(agg.history[HIST_SUCCESS_OFFSET + 17], 1.0f - SUCCESS_EMA_BETA, 1e-6f))
        FAIL("test_doc1_enriched_state_blocks", "Success EMA mismatch on coverage gain for op 17");
    if (agg.op_exec_counts[17] != 1 || agg.op_exec_counts[2] != 0)
        FAIL("test_doc1_enriched_state_blocks", "op_exec_counts must distinguish tested vs untested");
    if (agg.history[HIST_LAST_OP_OFFSET + 17] != 1.0f)
        FAIL("test_doc1_enriched_state_blocks", "last-op one-hot not set at index 17");

    /* Step 2: Operator 17 executes again with 0 new coverage -> success EMA decays */
    float r2 = agg_compute_reward(&agg, &s1);
    (void)r2;
    agg_update_history(&agg, 17);
    float op17_succ_after_fail = agg.history[HIST_SUCCESS_OFFSET + 17];
    if (op17_succ_after_fail >= (1.0f - SUCCESS_EMA_BETA))
        FAIL("test_doc1_enriched_state_blocks", "Op 17 success EMA must decay on zero-coverage step");

    agg_compute_reward(&agg, &s1);
    agg_update_history(&agg, 2);
    if (!floats_close(agg.history[HIST_SUCCESS_OFFSET + 17], op17_succ_after_fail, 1e-7f))
        FAIL("test_doc1_enriched_state_blocks", "Non-executed operator success EMA must stay unchanged");
    if (agg.history[HIST_LAST_OP_OFFSET + 17] != 0.0f || agg.history[HIST_LAST_OP_OFFSET + 2] != 1.0f)
        FAIL("test_doc1_enriched_state_blocks", "last-op one-hot must move cleanly from 17 to 2");

    if (agg.history[HIST_TELEM_OFFSET + LIVE_TELEM_RESERVED] != 0.0f)
        FAIL("test_doc1_enriched_state_blocks", "Reserved telemetry slot must remain 0.0f");

    PASS("test_doc1_enriched_state_blocks");
    return 0;
}

/* ---- Test 10: DOC-1 Real campaign telemetry & seed-local reset -------- */

static int test_doc1_telemetry_and_seed_reset(void)
{
    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm[AFL_BITMAP_BYTES];
    memset(bm, 0, sizeof(bm));
    bm[7] = 0x0F; /* 4 bits set */

    afl_snapshot_t s1 = {
        .trace_bits       = bm,
        .bitmap_size      = AFL_BITMAP_BYTES,
        .saved_crashes    = 2,
        .saved_hangs      = 1,
        .current_entry    = 0,
        .queued_items     = 250,
        .cycles_wo_finds  = 5,
        .cur_seed_len     = 1024,
        .cur_seed_exec_us = 2500,
    };

    float r1 = agg_compute_reward(&agg, &s1);
    agg_update_history(&agg, 1);

    struct mut_request_msg m1;
    agg_build_mut_request(&agg, &s1, r1, &m1);

    const float *telem = &m1.history_vec[HIST_TELEM_OFFSET];
    if (telem[LIVE_TELEM_COV_DENSITY] <= 0.0f || telem[LIVE_TELEM_COV_DENSITY] > 1.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "COV_DENSITY out of (0, 1]");
    if (!floats_close(telem[LIVE_TELEM_QUEUE_DEPTH], 0.25f, 1e-5f))
        FAIL("test_doc1_telemetry_and_seed_reset", "QUEUE_DEPTH scaling mismatch");
    if (!floats_close(telem[LIVE_TELEM_SEED_LEN_NORM], 0.25f, 1e-5f))
        FAIL("test_doc1_telemetry_and_seed_reset", "SEED_LEN_NORM scaling mismatch");
    if (telem[LIVE_TELEM_SEED_EXEC_PROG] <= 0.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "SEED_EXEC_PROG should be > 0 after op on seed 0");

    /* Switch to seed 1 -> seed-local progress must reset to 0.0f */
    afl_snapshot_t s2 = s1;
    s2.current_entry = 1;
    float r2 = agg_compute_reward(&agg, &s2);
    agg_update_history(&agg, 3);
    struct mut_request_msg m2;
    agg_build_mut_request(&agg, &s2, r2, &m2);
    if (m2.history_vec[HIST_TELEM_OFFSET + LIVE_TELEM_SEED_EXEC_PROG] != 0.0f)
        FAIL("test_doc1_telemetry_and_seed_reset", "Seed-local progress must reset to 0 on seed switch");

    PASS("test_doc1_telemetry_and_seed_reset");
    return 0;
}

/* ---- Test 11: Schema v3 MSG_MUT_REQ & MSG_DL_REWARD layout ------------ */

static int test_ppo9_mut_req_outcome_fields(void)
{
    if (sizeof(struct mut_request_msg) != 308)
        FAIL("test_ppo9_mut_req_outcome_fields", "sizeof(struct mut_request_msg) must be 308 bytes (schema v3)");
    if (sizeof(struct dl_reward_msg) != 15)
        FAIL("test_ppo9_mut_req_outcome_fields", "sizeof(struct dl_reward_msg) must be 15 bytes (schema v3)");
    if (PPO_STATE_DIM != 198 || HISTORY_DIM != 70 || ACTIVE_OPERATORS != 18)
        FAIL("test_ppo9_mut_req_outcome_fields", "PPO_STATE_DIM=198, HISTORY_DIM=70, ACTIVE_OPERATORS=18 expected");

    aggregator_t agg;
    agg_init(&agg);

    uint8_t bm0[AFL_BITMAP_BYTES], bm1[AFL_BITMAP_BYTES];
    memset(bm0, 0, sizeof(bm0));
    memset(bm1, 0, sizeof(bm1));
    bm1[0] = 0x07; /* 3 novel bits */

    afl_snapshot_t s0 = { .trace_bits = bm0, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 0 };
    afl_snapshot_t s1 = { .trace_bits = bm1, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 1, .found_new_bug = 1 };

    agg_compute_reward(&agg, &s0);
    float r1 = agg_compute_reward(&agg, &s1);

    struct mut_request_msg msg;
    agg_build_mut_request(&agg, &s1, r1, &msg);
    if (msg.delta_edges != 3 || msg.found_crash != 1 || msg.found_new_bug != 1)
        FAIL("test_ppo9_mut_req_outcome_fields", "delta_edges=3, found_crash=1, found_new_bug=1 expected");

    PASS("test_ppo9_mut_req_outcome_fields");
    return 0;
}

/* ---- Test 12: ENV-2 18-Operator Pool Boundary & Name Verification ----- */

static int test_env2_18_operators(void)
{
    if (TOTAL_OPERATORS != 18)
        FAIL("test_env2_18_operators", "TOTAL_OPERATORS must be 18");

    const size_t test_sizes[] = { 1, 2, 3, 4, 7, 255, 256, 257, 4096 };
    uint8_t donor[32];
    memset(donor, 0xAA, sizeof(donor));

    for (uint16_t op = 0; op < TOTAL_OPERATORS; op++) {
        const char *name = mutator_op_name(op);
        if (!name || strcmp(name, "unknown_op") == 0)
            FAIL("test_env2_18_operators", "Missing canonical name for operator");

        for (size_t si = 0; si < sizeof(test_sizes) / sizeof(test_sizes[0]); si++) {
            size_t sz = test_sizes[si];
            size_t cap = sz + 16;
            uint8_t *buf = (uint8_t *)malloc(cap);
            memset(buf, 0x42, cap);
            size_t out_sz = mutate_apply(op, buf, sz, donor, sizeof(donor), cap);
            if (out_sz == 0 || out_sz > cap) {
                free(buf);
                FAIL("test_env2_18_operators", "mutate_apply returned out-of-bounds length");
            }
            free(buf);
        }
    }

    /* Zero-length safety */
    uint8_t dummy[4] = {0};
    if (mutate_apply(OP_ARITH_INC_32, dummy, 0, NULL, 0, 4) != 0)
        FAIL("test_env2_18_operators", "Zero-length buffer must return 0");

    PASS("test_env2_18_operators");
    return 0;
}

/* ---- Test 13: ENV-3 crash_only vs generalized_fault Reward Modes ------ */

static int test_env3_fault_reward_modes(void)
{
    uint8_t bm[AFL_BITMAP_BYTES];
    memset(bm, 0, sizeof(bm));

    /* A) crash_only mode: non-crashing bug must NOT add +10.0 */
    aggregator_t agg_co;
    agg_init(&agg_co);
    agg_set_reward_mode(&agg_co, AGG_REWARD_CRASH_ONLY);

    afl_snapshot_t s_base = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 0, .found_new_bug = 0 };
    agg_compute_reward(&agg_co, &s_base);

    afl_snapshot_t s_bug_only = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 0, .found_new_bug = 1 };
    float r_co_bug = agg_compute_reward(&agg_co, &s_bug_only);
    if (!floats_close(r_co_bug, 0.0f, 1e-5f) || agg_co.last_found_new_bug != 1)
        FAIL("test_env3_fault_reward_modes", "crash_only must yield 0 reward on non-crashing bug while preserving indicator");

    /* B) generalized_fault mode: verify exact truth table (0, crash=10, bug=10, both=10) */
    aggregator_t agg_gf;
    agg_init(&agg_gf);
    agg_set_reward_mode(&agg_gf, AGG_REWARD_GENERALIZED_FAULT);
    agg_compute_reward(&agg_gf, &s_base);

    /* Non-crashing new bug -> +10.0 */
    float r_gf_bug = agg_compute_reward(&agg_gf, &s_bug_only);
    if (!floats_close(r_gf_bug, 10.0f, 1e-5f))
        FAIL("test_env3_fault_reward_modes", "generalized_fault must yield +10.0 on new non-crashing bug");

    /* Saved crash only -> +10.0 */
    afl_snapshot_t s_crash_only = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 1, .found_new_bug = 0 };
    float r_gf_crash = agg_compute_reward(&agg_gf, &s_crash_only);
    if (!floats_close(r_gf_crash, 10.0f, 1e-5f))
        FAIL("test_env3_fault_reward_modes", "generalized_fault must yield +10.0 on newly saved crash");

    /* Simultaneous new crash + new bug -> at most ONE +10.0 fault bonus (not 20.0!) */
    afl_snapshot_t s_both = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES, .saved_crashes = 2, .found_new_bug = 1 };
    float r_gf_both = agg_compute_reward(&agg_gf, &s_both);
    if (!floats_close(r_gf_both, 10.0f, 1e-5f))
        FAIL("test_env3_fault_reward_modes", "Simultaneous crash+bug must award single +10.0 bonus");

    PASS("test_env3_fault_reward_modes");
    return 0;
}

/* ---- Test 14: ENV-10 Strict Size String Validation -------------------- */

static int test_env10_size_parser(void)
{
    size_t out = 0;
    if (!mutator_parse_max_size_str(NULL, &out) || out != MUTATOR_DEFAULT_MAX_SIZE)
        FAIL("test_env10_size_parser", "NULL should resolve to MUTATOR_DEFAULT_MAX_SIZE (1 MiB)");
    if (!mutator_parse_max_size_str("256", &out) || out != 256)
        FAIL("test_env10_size_parser", "Valid '256' rejected");
    if (!mutator_parse_max_size_str("640", &out) || out != 640)
        FAIL("test_env10_size_parser", "Valid '640' rejected");
    if (!mutator_parse_max_size_str("1048576", &out) || out != 1048576)
        FAIL("test_env10_size_parser", "Valid '1048576' rejected");

    const char *bad_inputs[] = { "", "0", "-1", "+256", " 256", "256b", "abc", "999999999999" };
    for (size_t i = 0; i < sizeof(bad_inputs) / sizeof(bad_inputs[0]); i++) {
        if (mutator_parse_max_size_str(bad_inputs[i], &out) != 0)
            FAIL("test_env10_size_parser", "Invalid size string was not rejected");
    }

    PASS("test_env10_size_parser");
    return 0;
}

/* ---- Test 15: ENV-10 Step 7 afl_custom_fuzz() Size Policy Matrix ------ */

static int test_env10_custom_fuzz_matrix(void)
{
    setenv("MUTATOR_DISABLE_IPC", "1", 1);
    unsetenv("LAVA_BUG_SHM_PATH");

    /* 1. Default 1 MiB LAVA-M configuration: verify 255, 256, 257, 915, 6972, 31872, 43056 B */
    unsetenv("MUTATOR_MAX_SIZE_BYTES");
    unsetenv("AFL_CUSTOM_MUTATOR_MAX_SIZE");
    mutator_state_t *st_lava = afl_custom_init(NULL, 12345);
    if (!st_lava || st_lava->configured_limit != 1048576UL)
        FAIL("test_env10_custom_fuzz_matrix", "Default LAVA init failed or limit != 1 MiB");

    const size_t lava_sizes[] = { 175, 255, 256, 257, 915, 6972, 31872, 43056 };
    for (size_t i = 0; i < sizeof(lava_sizes) / sizeof(lava_sizes[0]); i++) {
        size_t sz = lava_sizes[i];
        uint8_t *in_buf = (uint8_t *)malloc(sz);
        for (size_t b = 0; b < sz; b++)
            in_buf[b] = (uint8_t)(b & 0xFFU);

        uint8_t *out_ptr = NULL;
        size_t mlen = afl_custom_fuzz(st_lava, in_buf, sz, &out_ptr, NULL, 0, 1048576UL);
        if (!out_ptr || mlen == 0 || mlen > 1048576UL) {
            free(in_buf);
            afl_custom_deinit(st_lava);
            FAIL("test_env10_custom_fuzz_matrix", "Eligible LAVA seed failed or truncated");
        }
        /* For length-preserving ops (all except OP_BLOCK_DEL=11 and OP_BLOCK_INS=12), mlen == sz */
        if (st_lava->last_action != OP_BLOCK_DEL && st_lava->last_action != OP_BLOCK_INS && mlen != sz) {
            free(in_buf);
            afl_custom_deinit(st_lava);
            FAIL("test_env10_custom_fuzz_matrix", "Length-preserving op altered seed size (silent truncation!)");
        }
        free(in_buf);
    }

    /* Verify AFL++ max_size < configured_limit is strictly respected */
    uint8_t sample_500[500];
    memset(sample_500, 0x11, sizeof(sample_500));
    uint8_t *out_clamped = NULL;
    size_t m_clamped = afl_custom_fuzz(st_lava, sample_500, 500, &out_clamped, NULL, 0, 300);
    if (m_clamped != 0 || out_clamped != NULL) {
        afl_custom_deinit(st_lava);
        FAIL("test_env10_custom_fuzz_matrix", "Seed exceeding AFL++ max_size must be skipped cleanly");
    }
    afl_custom_deinit(st_lava);

    /* 2. UART 640 B configuration: verify 512 and 640 accepted, 641 rejected */
    setenv("MUTATOR_MAX_SIZE_BYTES", "640", 1);
    mutator_state_t *st_uart = afl_custom_init(NULL, 99);
    if (!st_uart || st_uart->configured_limit != 640UL)
        FAIL("test_env10_custom_fuzz_matrix", "UART 640B init failed");
    uint8_t uart_buf[641];
    memset(uart_buf, 0x33, sizeof(uart_buf));
    uint8_t *u_out = NULL;
    if (afl_custom_fuzz(st_uart, uart_buf, 512, &u_out, NULL, 0, 1048576UL) == 0 || !u_out)
        FAIL("test_env10_custom_fuzz_matrix", "UART 512B input failed");
    if (afl_custom_fuzz(st_uart, uart_buf, 640, &u_out, NULL, 0, 1048576UL) == 0 || !u_out)
        FAIL("test_env10_custom_fuzz_matrix", "UART 640B input failed");
    if (afl_custom_fuzz(st_uart, uart_buf, 641, &u_out, NULL, 0, 1048576UL) != 0 || u_out != NULL)
        FAIL("test_env10_custom_fuzz_matrix", "UART 641B input must be skipped");
    afl_custom_deinit(st_uart);

    /* 3. Modbus 256 B configuration: 256 accepted, 257 skipped WITHOUT corrupting PPO exec counter */
    setenv("MUTATOR_MAX_SIZE_BYTES", "256", 1);
    mutator_state_t *st_mb = afl_custom_init(NULL, 77);
    uint8_t mb_buf[257];
    memset(mb_buf, 0x55, sizeof(mb_buf));
    uint8_t *mb_out = NULL;
    if (afl_custom_fuzz(st_mb, mb_buf, 256, &mb_out, NULL, 0, 1048576UL) == 0 || !mb_out)
        FAIL("test_env10_custom_fuzz_matrix", "Modbus 256B input failed");
    uint64_t execs_before_skip = st_mb->agg.total_execs;
    if (afl_custom_fuzz(st_mb, mb_buf, 257, &mb_out, NULL, 0, 1048576UL) != 0 || mb_out != NULL)
        FAIL("test_env10_custom_fuzz_matrix", "Modbus 257B input must be rejected");
    if (st_mb->agg.total_execs != execs_before_skip || st_mb->skipped_oversize_count != 1ULL)
        FAIL("test_env10_custom_fuzz_matrix", "Skipped oversized seed must not advance PPO total_execs");
    afl_custom_deinit(st_mb);

    /* 4. Invalid env override must fail afl_custom_init() explicitly */
    setenv("MUTATOR_MAX_SIZE_BYTES", "invalid_size", 1);
    if (afl_custom_init(NULL, 1) != NULL)
        FAIL("test_env10_custom_fuzz_matrix", "Invalid MUTATOR_MAX_SIZE_BYTES must return NULL");

    unsetenv("MUTATOR_MAX_SIZE_BYTES");
    unsetenv("MUTATOR_DISABLE_IPC");
    PASS("test_env10_custom_fuzz_matrix");
    return 0;
}

/* ---- Test 16: ENV-3 SHM Bug Harvesting, Oracle & Deduplication -------- */

static int test_env3_shm_harvest_and_dedup(void)
{
    char shm_path[128], oracle_path[128], wit_dir[128], events_path[128];
    pid_t pid = getpid();
    snprintf(shm_path, sizeof(shm_path), "/tmp/test_lava_shm_%d.bin", (int)pid);
    snprintf(oracle_path, sizeof(oracle_path), "/tmp/test_lava_oracle_%d.txt", (int)pid);
    snprintf(wit_dir, sizeof(wit_dir), "/tmp/test_lava_wit_%d", (int)pid);
    snprintf(events_path, sizeof(events_path), "/tmp/test_lava_events_%d.jsonl", (int)pid);

    /* Create oracle with validated bug 235 only (bug 999 is unvalidated) */
    FILE *ofp = fopen(oracle_path, "w");
    fprintf(ofp, "235\n");
    fclose(ofp);

    setenv("MUTATOR_DISABLE_IPC", "1", 1);
    setenv("LAVA_BUG_SHM_PATH", shm_path, 1);
    setenv("LAVA_VALIDATED_BUGS_FILE", oracle_path, 1);
    setenv("LAVA_WITNESS_DIR", wit_dir, 1);
    setenv("LAVA_BUG_EVENTS_PATH", events_path, 1);
    setenv("FUZZ_REWARD_MODE", "generalized_fault", 1);
    setenv("FUZZ_TARGET_NAME", "base64", 1);

    mutator_state_t *st = afl_custom_init(NULL, 42);
    if (!st || !st->lava_shm)
        FAIL("test_env3_shm_harvest_and_dedup", "Failed to init mutator with LAVA SHM");

    uint8_t seed_buf[64];
    memset(seed_buf, 0x61, sizeof(seed_buf));
    uint8_t *out_ptr = NULL;

    /* Mutate #1 -> simulate target triggering validated bug 235 + unvalidated bug 999 */
    (void)afl_custom_fuzz(st, seed_buf, sizeof(seed_buf), &out_ptr, NULL, 0, 1024);
    st->lava_shm->bug_ids[0] = 235U;
    st->lava_shm->bug_ids[1] = 999U;
    st->lava_shm->count      = 2U;

    /* Mutate #2 -> harvests execution #1: must detect 1 new validated bug! */
    (void)afl_custom_fuzz(st, seed_buf, sizeof(seed_buf), &out_ptr, NULL, 0, 1024);
    if (st->agg.last_found_new_bug != 1 || st->unique_valid_bugs != 1 || st->unique_unvalid_bugs != 1)
        FAIL("test_env3_shm_harvest_and_dedup", "First activation of bug 235 must set last_found_new_bug=1");

    /* Simulate repeated trigger of SAME bug 235 on execution #2 */
    st->lava_shm->bug_ids[0] = 235U;
    st->lava_shm->count      = 1U;

    /* Mutate #3 -> harvests execution #2: duplicate bug 235 must NOT re-trigger new-bug bonus! */
    (void)afl_custom_fuzz(st, seed_buf, sizeof(seed_buf), &out_ptr, NULL, 0, 1024);
    if (st->agg.last_found_new_bug != 0 || st->unique_valid_bugs != 1)
        FAIL("test_env3_shm_harvest_and_dedup", "Repeated activation of bug 235 must yield last_found_new_bug=0");

    /* Check witness file bug_235.bin exists on disk */
    char wit_235[256], wit_999[256];
    snprintf(wit_235, sizeof(wit_235), "%s/bug_235.bin", wit_dir);
    snprintf(wit_999, sizeof(wit_999), "%s/bug_999.bin", wit_dir);
    struct stat ws;
    if (stat(wit_235, &ws) != 0 || ws.st_size <= 0)
        FAIL("test_env3_shm_harvest_and_dedup", "Witness file bug_235.bin was not retained");

    afl_custom_deinit(st);

    /* Cleanup temp test artifacts */
    unlink(shm_path);
    unlink(oracle_path);
    unlink(events_path);
    unlink(wit_235);
    unlink(wit_999);
    rmdir(wit_dir);

    unsetenv("MUTATOR_DISABLE_IPC");
    unsetenv("LAVA_BUG_SHM_PATH");
    unsetenv("LAVA_VALIDATED_BUGS_FILE");
    unsetenv("LAVA_WITNESS_DIR");
    unsetenv("LAVA_BUG_EVENTS_PATH");
    unsetenv("FUZZ_REWARD_MODE");
    unsetenv("FUZZ_TARGET_NAME");

    PASS("test_env3_shm_harvest_and_dedup");
    return 0;
}

/* ---- Test 17: DL-4 Continuous Energy afl_custom_fuzz_count Hook ------- */

static int test_dl_energy_fuzz_count(void)
{
    setenv("MUTATOR_DISABLE_IPC", "1", 1);
    unsetenv("LAVA_BUG_SHM_PATH");

    afl_state_t fake_afl;
    memset(&fake_afl, 0, sizeof(fake_afl));
    fake_afl.stage_max = 200U;

    mutator_state_t *st = afl_custom_init(&fake_afl, 99);
    if (!st)
        FAIL("test_dl_energy_fuzz_count", "afl_custom_init failed");

    /* Without DL IPC connected (e.g. random mode), stage_max passes through unchanged */
    uint8_t dummy[8] = {0};
    uint32_t cnt = afl_custom_fuzz_count(st, dummy, sizeof(dummy));
    if (cnt != 200U) {
        afl_custom_deinit(st);
        FAIL("test_dl_energy_fuzz_count", "Disconnected DL IPC must preserve base stage_max=200");
    }

    afl_custom_deinit(st);
    unsetenv("MUTATOR_DISABLE_IPC");
    PASS("test_dl_energy_fuzz_count");
    return 0;
}

/* ---- Main ------------------------------------------------------------- */

/* ---- Dense reward shaping (meta-learning extension) -------------------- */

static int test_dense_reward_shaping(void)
{
    const char *name = "test_dense_reward_shaping";
    static aggregator_t agg, plain;
    static uint8_t bm[AFL_BITMAP_BYTES];
    agg_init(&agg);
    agg_set_shaping(&agg, AGG_SHAPING_DENSE);
    agg_set_shaping_weights(&agg, SHAPING_W_HITCOUNT_EXP2, SHAPING_W_LOCAL_EXP2);
    agg_set_cov_term(&agg, AGG_COV_LINEAR);
    agg_init(&plain);
    agg_set_cov_term(&plain, AGG_COV_LINEAR);

    afl_snapshot_t snap = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES,
                            .current_entry = 0, .queued_items = 1 };

    /* 0: first trace of the first parent only fills its baseline */
    memset(bm, 0, sizeof(bm)); bm[5] = 1;
    (void)agg_compute_reward(&agg, &snap);
    (void)agg_compute_reward(&plain, &snap);

    /* 1: two globally new edges -> base reward only (2 bits + novelty 1) */
    memset(bm, 0, sizeof(bm)); bm[10] = 1; bm[20] = 1;
    float r1 = agg_compute_reward(&agg, &snap);
    (void)agg_compute_reward(&plain, &snap);
    if (!floats_close(r1, 3.0f, 1e-5f)) FAIL(name, "globally new edges must not get local bonus");

    /* 2: same seed, already-seen edge -> 0 */
    memset(bm, 0, sizeof(bm)); bm[10] = 1;
    float r2 = agg_compute_reward(&agg, &snap);
    (void)agg_compute_reward(&plain, &snap);
    if (!floats_close(r2, 0.0f, 1e-6f)) FAIL(name, "repeat edge on same seed must give 0");

    /* 3: parent seed changes (entry 0 -> 1); this execution still belongs to seed 0 */
    snap.current_entry = 1;
    float r3 = agg_compute_reward(&agg, &snap);
    (void)agg_compute_reward(&plain, &snap);
    if (!floats_close(r3, 0.0f, 1e-6f)) FAIL(name, "seed change step must give 0");

    /* 4: first mutant of the new seed on a fully known path: it only sets the
     *    new parent's baseline and must not be paid (formerly +0.5 / +0.25) */
    memset(bm, 0, sizeof(bm)); bm[10] = 1; bm[20] = 1;
    float r4 = agg_compute_reward(&agg, &snap);
    float p4 = agg_compute_reward(&plain, &snap);
    if (!floats_close(r4, 0.0f, 1e-6f)) FAIL(name, "first mutant of a new seed must not get the local bonus");
    if (!floats_close(p4, 0.0f, 1e-6f)) FAIL(name, "shaping must be off by default");

    /* 5: a later mutant reaching an edge known globally but new for this
     *    parent -> local bonus 0.5 * 1/4 */
    /* edge 5 is globally known (step 0) but new for seed 1 */
    memset(bm, 0, sizeof(bm)); bm[5] = 1; bm[10] = 1; bm[20] = 1;
    float r5 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r5, 0.5f * 1.0f / 4.0f, 1e-5f)) FAIL(name, "seed-local novelty bonus wrong");

    /* 6: AFL++ queued the input without a new edge -> hit-count bonus */
    memset(bm, 0, sizeof(bm)); bm[10] = 1;
    snap.queued_items = 2;
    float r6 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r6, SHAPING_W_HITCOUNT_EXP2, 1e-5f)) FAIL(name, "hit-count bonus wrong");
    if (agg.shaped_reward_execs != 2) FAIL(name, "shaped_reward_execs counter wrong");

    PASS(name);
    return 0;
}

/* A trace produced by AFL++ itself (trim/calibration of the next seed) must
 * not be credited to our operator, must not enter the global map, and serves
 * as the new parent's local-novelty baseline. Crashes are still credited. */
static int test_foreign_trace_not_credited(void)
{
    const char *name = "test_foreign_trace_not_credited";
    static aggregator_t agg;
    static uint8_t bm[AFL_BITMAP_BYTES];
    agg_init(&agg);
    agg_set_shaping(&agg, AGG_SHAPING_DENSE);
    afl_snapshot_t snap = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES,
                            .current_entry = 0, .queued_items = 1 };

    memset(bm, 0, sizeof(bm)); bm[1] = 1;
    (void)agg_compute_reward(&agg, &snap);           /* baseline of seed 0 */

    /* Seed switch with a foreign trace containing edges 1, 50, 60 */
    snap.current_entry = 1; snap.trace_foreign = 1;
    memset(bm, 0, sizeof(bm)); bm[1] = 1; bm[50] = 1; bm[60] = 1;
    float r1 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r1, 0.0f, 1e-6f)) FAIL(name, "foreign trace must earn nothing");
    if (agg.foreign_trace_execs != 1) FAIL(name, "foreign_trace_execs counter wrong");
    if (agg.global_bitmap[50]) FAIL(name, "foreign trace must not enter the global map");

    /* Our first mutant of seed 1 reaches edge 50 for real: globally new */
    snap.trace_foreign = 0;
    memset(bm, 0, sizeof(bm)); bm[1] = 1; bm[50] = 1;
    float r2 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r2, 2.0f, 1e-5f)) FAIL(name, "edge seen only in a foreign trace must stay creditable");

    /* Baseline came from the foreign trace: edge 60 is not locally new,
     * and a crash on a foreign step is still paid */
    snap.current_entry = 2; snap.trace_foreign = 1; snap.saved_crashes = 1;
    memset(bm, 0, sizeof(bm)); bm[60] = 1;
    float r3 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r3, 10.0f, 1e-4f)) FAIL(name, "crash on a foreign step must still be paid");

    PASS(name);
    return 0;
}

/* Default shaping weights are the reduced ones; a local-novelty step pays w_local/4 */
static int test_default_shaping_weights(void)
{
    const char *name = "test_default_shaping_weights";
    static aggregator_t agg;
    static uint8_t bm[AFL_BITMAP_BYTES];
    agg_init(&agg);
    agg_set_shaping(&agg, AGG_SHAPING_DENSE);
    if (!floats_close(agg.w_hitcount, 0.05f, 1e-6f) || !floats_close(agg.w_local, 0.10f, 1e-6f))
        FAIL(name, "default weights wrong");
    afl_snapshot_t snap = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES,
                            .current_entry = 0, .queued_items = 1 };
    memset(bm, 0, sizeof(bm)); bm[1] = 1; bm[2] = 1;
    (void)agg_compute_reward(&agg, &snap);            /* baseline + global edges */
    snap.current_entry = 1;
    memset(bm, 0, sizeof(bm)); bm[1] = 1;
    (void)agg_compute_reward(&agg, &snap);            /* switch */
    memset(bm, 0, sizeof(bm)); bm[1] = 1;
    (void)agg_compute_reward(&agg, &snap);            /* baseline of seed 1 */
    memset(bm, 0, sizeof(bm)); bm[1] = 1; bm[2] = 1;
    float r = agg_compute_reward(&agg, &snap);        /* edge 2 new for seed 1 */
    if (!floats_close(r, 0.10f / 4.0f, 1e-6f)) FAIL(name, "local bonus with default weights wrong");
    PASS(name);
    return 0;
}

/* The default coverage term is log2(1 + d_cov); linear is the original */
static int test_log_coverage_term(void)
{
    const char *name = "test_log_coverage_term";
    static aggregator_t lg, ln;
    static uint8_t bm[AFL_BITMAP_BYTES];
    agg_init(&lg);
    agg_init(&ln);
    agg_set_cov_term(&ln, AGG_COV_LINEAR);
    afl_snapshot_t snap = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES };

    memset(bm, 0, sizeof(bm));
    for (int i = 0; i < 100; i++) bm[i * 7] = 1;
    float a = agg_compute_reward(&lg, &snap);
    float b = agg_compute_reward(&ln, &snap);
    if (!floats_close(a, log2f(101.0f) + 1.0f, 1e-4f)) FAIL(name, "log term wrong");
    if (!floats_close(b, 101.0f, 1e-4f)) FAIL(name, "linear term wrong");

    PASS(name);
    return 0;
}

/* A crashing/timed-out execution leaves AFL++'s simplify_trace() output in the
 * shared map (0x01 = not hit, 0x80 = hit, zero words -> 0x0101010101010101).
 * It must not count as ~65k new edges nor poison the global coverage map. */
static int test_simplified_crash_map_ignored(void)
{
    const char *name = "test_simplified_crash_map_ignored";
    static aggregator_t agg;
    static uint8_t bm[AFL_BITMAP_BYTES];
    agg_init(&agg);
    afl_snapshot_t snap = { .trace_bits = bm, .bitmap_size = AFL_BITMAP_BYTES };

    memset(bm, 0, sizeof(bm)); bm[10] = 1;
    float r1 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r1, 2.0f, 1e-5f)) FAIL(name, "baseline new edge reward wrong");

    /* Crash execution: simplified map, crash saved -> only the +10 bonus */
    memset(bm, 0x01, sizeof(bm)); bm[10] = 0x80; bm[30] = 0x80;
    snap.saved_crashes = 1;
    float r2 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r2, 10.0f, 1e-4f)) /* LAMBDA_CRASH */ FAIL(name, "simplified map must give crash bonus only");
    if (agg.simplified_map_execs != 1) FAIL(name, "simplified_map_execs counter wrong");

    /* Afterwards a genuinely new edge hit once must still be rewarded */
    memset(bm, 0, sizeof(bm)); bm[40] = 1;
    float r3 = agg_compute_reward(&agg, &snap);
    if (!floats_close(r3, 2.0f, 1e-5f)) FAIL(name, "global map was poisoned by the crash map");

    PASS(name);
    return 0;
}

int main(void)
{
    int failures = 0;

    failures += test_zero_reward();
    failures += test_crash_novelty_reward();
    failures += test_fold_nonzero();
    failures += test_no_double_count();
    failures += test_history_decay();
    failures += test_build_mut_request();
    failures += test_rew2_alternating_paths();
    failures += test_rew4_state_decoupling();
    failures += test_doc1_enriched_state_blocks();
    failures += test_doc1_telemetry_and_seed_reset();
    failures += test_ppo9_mut_req_outcome_fields();
    failures += test_env2_18_operators();
    failures += test_env3_fault_reward_modes();
    failures += test_env10_size_parser();
    failures += test_env10_custom_fuzz_matrix();
    failures += test_env3_shm_harvest_and_dedup();
    failures += test_dl_energy_fuzz_count();
    failures += test_dense_reward_shaping();
    failures += test_simplified_crash_map_ignored();
    failures += test_foreign_trace_not_credited();
    failures += test_log_coverage_term();
    failures += test_default_shaping_weights();

    if (failures == 0) {
        printf("\n[PASS] Aggregator & Mutator unit tests succeeded. (%d/19)\n",
               19 - failures);
        return 0;
    } else {
        fprintf(stderr, "\n[FAIL] %d test(s) failed.\n", failures);
        return 1;
    }
}

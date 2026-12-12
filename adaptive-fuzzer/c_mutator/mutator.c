/*
 * mutator.c – AFL++ Custom Mutator entry points (ENV-2, ENV-3, ENV-10).
 *
 * Implements:
 *   - ENV-10: Validated dynamic per-target buffer sizing (1 MiB default,
 *             strict strtoull parsing, zero silent truncation, clean oversized
 *             seed skipping before PPO/DL attribution).
 *   - ENV-3 : Shared-memory LAVA-M bug-event harvesting, oracle validation,
 *             first-sighting witness file retention, bug_events.jsonl logging,
 *             and configurable crash_only vs generalized_fault rewards.
 *   - ENV-2 : 18-operator dispatch and Schema v3 308-byte MSG_MUT_REQ / 15-byte
 *             MSG_DL_REWARD IPC integration.
 */

#include "mutator.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

/* -------------------------------------------------------------------------
 * Monotonic clock & bitset helpers
 * ------------------------------------------------------------------------- */

static double monotonic_now_sec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0)
        return 0.0;
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int bitset_test(const uint8_t *bits, uint32_t id)
{
    if (!bits || id >= LAVA_MAX_BUG_ID)
        return 0;
    return (bits[id >> 3] & (uint8_t)(1u << (id & 7u))) != 0;
}

static inline void bitset_set(uint8_t *bits, uint32_t id)
{
    if (!bits || id >= LAVA_MAX_BUG_ID)
        return;
    bits[id >> 3] |= (uint8_t)(1u << (id & 7u));
}

static int mkdir_if_missing(const char *dir_path)
{
    if (!dir_path || !dir_path[0])
        return 0;
    struct stat st;
    if (stat(dir_path, &st) == 0 && S_ISDIR(st.st_mode))
        return 1;
    if (mkdir(dir_path, 0755) == 0 || errno == EEXIST)
        return 1;
    return 0;
}

/* -------------------------------------------------------------------------
 * ENV-10 Step 2: Strict size parser
 * ------------------------------------------------------------------------- */

int mutator_parse_max_size_str(const char *val, size_t *out_size)
{
    if (!out_size)
        return 0;

    if (!val) {
        *out_size = MUTATOR_DEFAULT_MAX_SIZE;
        return 1;
    }

    /* Reject empty or leading whitespace / sign characters */
    if (val[0] == '\0' || isspace((unsigned char)val[0]) ||
        val[0] == '-' || val[0] == '+') {
        return 0;
    }

    for (const char *p = val; *p != '\0'; p++) {
        if (!isdigit((unsigned char)*p))
            return 0;
    }

    errno = 0;
    char *endptr = NULL;
    unsigned long long parsed = strtoull(val, &endptr, 10);
    if (errno == ERANGE || endptr == val || (endptr && *endptr != '\0'))
        return 0;

    if (parsed == 0ULL || parsed > (unsigned long long)MUTATOR_MAX_ALLOWED_SIZE ||
        parsed > (unsigned long long)SIZE_MAX) {
        return 0;
    }

    *out_size = (size_t)parsed;
    return 1;
}

/* -------------------------------------------------------------------------
 * ENV-3: Shared-memory channel, oracle loader & witness retention
 * ------------------------------------------------------------------------- */

static int init_lava_bug_channel(mutator_state_t *state)
{
    state->lava_shm_fd = -1;
    state->lava_shm    = NULL;

    const char *shm_path = getenv(LAVA_BUG_SHM_ENV);
    if (!shm_path || !shm_path[0])
        return 1; /* Not enabled (e.g., Modbus / UART campaign) */

    strncpy(state->lava_shm_path, shm_path, sizeof(state->lava_shm_path) - 1);

    int fd = open(shm_path, O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        perror("[mutator] open LAVA_BUG_SHM_PATH failed");
        return 0;
    }

    if (ftruncate(fd, (off_t)sizeof(lava_bug_shm_t)) != 0) {
        perror("[mutator] ftruncate LAVA_BUG_SHM_PATH failed");
        close(fd);
        return 0;
    }

    void *addr = mmap(NULL, sizeof(lava_bug_shm_t),
                      PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (addr == MAP_FAILED) {
        perror("[mutator] mmap LAVA_BUG_SHM_PATH failed");
        close(fd);
        return 0;
    }

    state->lava_shm_fd = fd;
    state->lava_shm    = (lava_bug_shm_t *)addr;
    memset(state->lava_shm, 0, sizeof(lava_bug_shm_t));
    state->lava_shm->magic   = LAVA_BUG_SHM_MAGIC;
    state->lava_shm->version = LAVA_BUG_SHM_VERSION;

    state->seen_bug_bits = (uint8_t *)calloc(1, LAVA_BITSET_BYTES);
    if (!state->seen_bug_bits)
        return 0;

    const char *oracle_path = getenv("LAVA_VALIDATED_BUGS_FILE");
    if (oracle_path && oracle_path[0]) {
        FILE *fp = fopen(oracle_path, "r");
        if (!fp) {
            fprintf(stderr, "[mutator] ERROR: cannot open LAVA_VALIDATED_BUGS_FILE=%s\n",
                    oracle_path);
            return 0;
        }
        state->valid_bug_bits = (uint8_t *)calloc(1, LAVA_BITSET_BYTES);
        if (!state->valid_bug_bits) {
            fclose(fp);
            return 0;
        }
        char line[128];
        uint32_t loaded = 0;
        while (fgets(line, sizeof(line), fp) != NULL) {
            char *end = NULL;
            unsigned long id = strtoul(line, &end, 10);
            if (end != line && id < LAVA_MAX_BUG_ID) {
                bitset_set(state->valid_bug_bits, (uint32_t)id);
                loaded++;
            }
        }
        fclose(fp);
        state->has_oracle_file = 1u;
        fprintf(stderr, "[mutator] loaded %u validated bug IDs from %s\n",
                loaded, oracle_path);
    }

    const char *wit_dir = getenv("LAVA_WITNESS_DIR");
    if (wit_dir && wit_dir[0]) {
        strncpy(state->witness_dir, wit_dir, sizeof(state->witness_dir) - 1);
        mkdir_if_missing(state->witness_dir);
    }

    const char *events_path = getenv("LAVA_BUG_EVENTS_PATH");
    if (events_path && events_path[0]) {
        state->bug_events_fp = fopen(events_path, "a");
        if (state->bug_events_fp)
            setvbuf(state->bug_events_fp, NULL, _IOLBF, 0);
    }

    return 1;
}

static void reset_lava_shm_for_exec(mutator_state_t *state)
{
    if (!state || !state->lava_shm)
        return;
    __atomic_store_n(&state->lava_shm->count, 0U, __ATOMIC_RELEASE);
    __atomic_store_n(&state->lava_shm->overflow, 0U, __ATOMIC_RELEASE);
    __atomic_fetch_add(&state->lava_shm->exec_seq, 1ULL, __ATOMIC_ACQ_REL);
}

static int write_witness_file(const char *dir, uint32_t bug_id,
                              const uint8_t *buf, size_t len,
                              char *out_path, size_t out_path_sz)
{
    if (!dir || !dir[0] || !buf || len == 0) {
        if (out_path && out_path_sz > 0)
            out_path[0] = '\0';
        return 0;
    }

    char tmp_path[512];
    char final_path[512];
    snprintf(tmp_path, sizeof(tmp_path), "%s/.bug_%u.bin.tmp", dir, bug_id);
    snprintf(final_path, sizeof(final_path), "%s/bug_%u.bin", dir, bug_id);

    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_WRONLY, 0644);
    if (fd < 0)
        return 0;

    size_t written = 0;
    while (written < len) {
        ssize_t w = write(fd, buf + written, len - written);
        if (w <= 0) {
            close(fd);
            unlink(tmp_path);
            return 0;
        }
        written += (size_t)w;
    }
    close(fd);

    if (rename(tmp_path, final_path) != 0) {
        unlink(tmp_path);
        return 0;
    }

    if (out_path && out_path_sz > 0) {
        strncpy(out_path, final_path, out_path_sz - 1);
        out_path[out_path_sz - 1] = '\0';
    }
    return 1;
}

/**
 * harvest_pending_lava_bugs – Inspect shared-memory bug events produced by the
 *                             immediately preceding mutated execution (ENV-3).
 *
 * Returns 1 if at least one newly discovered validated bug ID was triggered
 * during that execution, else 0.
 */
static uint8_t harvest_pending_lava_bugs(mutator_state_t *state,
                                         uint8_t saved_crash,
                                         uint32_t seed_id,
                                         uint64_t exec_id)
{
    if (!state || !state->lava_shm || !state->seen_bug_bits)
        return 0u;

    uint32_t cnt = __atomic_load_n(&state->lava_shm->count, __ATOMIC_ACQUIRE);
    uint8_t overflow = __atomic_load_n(&state->lava_shm->overflow, __ATOMIC_ACQUIRE);
    if (cnt == 0U)
        return 0u;
    if (cnt > LAVA_BUG_MAX_PER_EXEC)
        cnt = LAVA_BUG_MAX_PER_EXEC;

    uint8_t found_new_validated = 0u;
    double elapsed = monotonic_now_sec() - state->start_monotonic_s;
    if (elapsed < 0.0)
        elapsed = 0.0;

    for (uint32_t i = 0; i < cnt; i++) {
        uint32_t bug_id = state->lava_shm->bug_ids[i];
        int is_validated = state->has_oracle_file
                           ? bitset_test(state->valid_bug_bits, bug_id)
                           : (bug_id < LAVA_MAX_BUG_ID ? 1 : 0);

        int already_seen = (bug_id < LAVA_MAX_BUG_ID)
                           ? bitset_test(state->seen_bug_bits, bug_id)
                           : 1;

        if (!already_seen && bug_id < LAVA_MAX_BUG_ID) {
            bitset_set(state->seen_bug_bits, bug_id);
            char witness_path[512];
            witness_path[0] = '\0';

            write_witness_file(state->witness_dir, bug_id,
                               state->out_buf, state->last_mutated_len,
                               witness_path, sizeof(witness_path));

            if (is_validated) {
                found_new_validated = 1u;
                state->unique_valid_bugs++;
            } else {
                state->unique_unvalid_bugs++;
            }

            if (state->bug_events_fp) {
                fprintf(state->bug_events_fp,
                        "{\"target\":\"%s\",\"bug_id\":%u,\"validated\":%s,"
                        "\"is_new_bug\":true,\"exec_id\":%llu,\"seed_id\":%u,"
                        "\"action_id\":%u,\"op_name\":\"%s\","
                        "\"elapsed_sec\":%.6f,\"saved_crash\":%u,"
                        "\"shm_overflow\":%u,\"input_len\":%zu,"
                        "\"witness_path\":\"%s\"}\n",
                        state->target_name,
                        bug_id,
                        is_validated ? "true" : "false",
                        (unsigned long long)exec_id,
                        seed_id,
                        (unsigned)state->last_action,
                        mutator_op_name(state->last_action),
                        elapsed,
                        (unsigned)saved_crash,
                        (unsigned)overflow,
                        state->last_mutated_len,
                        witness_path);
            }
        }
    }

    __atomic_store_n(&state->lava_shm->count, 0U, __ATOMIC_RELEASE);
    __atomic_store_n(&state->lava_shm->overflow, 0U, __ATOMIC_RELEASE);
    return found_new_validated;
}

/* -------------------------------------------------------------------------
 * Internal scheduling & feedback helpers
 * ------------------------------------------------------------------------- */

static uint16_t fallback_action(void)
{
    return (uint16_t)((unsigned)rand() % TOTAL_OPERATORS);
}

/* Compute DL-4 continuous energy multiplier in [0.2, 4.0] from running Q z-scores */
static float update_dl_energy_scale(mutator_state_t *state, float q_val)
{
    if (!state || !isfinite(q_val))
        return 1.0f;

    state->dl_q_ring[state->dl_q_pos] = q_val;
    state->dl_q_pos = (state->dl_q_pos + 1U) % DL_ENERGY_RING_CAP;
    if (state->dl_q_count < DL_ENERGY_RING_CAP)
        state->dl_q_count++;

    if (state->dl_q_count < 10U) {
        state->last_energy_scale = 1.0f;
        return 1.0f;
    }

    double sum = 0.0;
    for (uint32_t i = 0; i < state->dl_q_count; i++)
        sum += (double)state->dl_q_ring[i];
    double mean = sum / (double)state->dl_q_count;

    double var_sum = 0.0;
    for (uint32_t i = 0; i < state->dl_q_count; i++) {
        double d = (double)state->dl_q_ring[i] - mean;
        var_sum += d * d;
    }
    double std_dev = sqrt(var_sum / (double)state->dl_q_count);
    double z = ((double)q_val - mean) / (std_dev + 1e-6);
    double scale = 1.0 + 0.5 * z;
    if (scale < 0.2)
        scale = 0.2;
    else if (scale > 4.0)
        scale = 4.0;

    state->last_energy_scale = (float)scale;
    return state->last_energy_scale;
}

struct seed_op_stats {
    uint32_t len;
    uint32_t plays[TOTAL_OPERATORS];
    uint32_t wins[TOTAL_OPERATORS];   /* reward > 0                 */
    uint32_t cov[TOTAL_OPERATORS];    /* new global coverage        */
};

static struct seed_op_stats *seed_ops_at(mutator_state_t *state, uint32_t entry)
{
    if (entry >= state->seed_ops_cap) {
        size_t cap = state->seed_ops_cap ? state->seed_ops_cap : 256;
        while (cap <= entry)
            cap *= 2;
        struct seed_op_stats *grown =
            (struct seed_op_stats *)realloc(state->seed_ops, cap * sizeof(*grown));
        if (!grown)
            return NULL;
        memset(grown + state->seed_ops_cap, 0, (cap - state->seed_ops_cap) * sizeof(*grown));
        state->seed_ops     = grown;
        state->seed_ops_cap = cap;
    }
    return &state->seed_ops[entry];
}

static void seed_ops_dump(mutator_state_t *state)
{
    if (!state->seed_ops_path[0] || !state->seed_ops)
        return;
    FILE *fp = fopen(state->seed_ops_path, "w");
    if (!fp) {
        fprintf(stderr, "[mutator] cannot write %s\n", state->seed_ops_path);
        return;
    }
    fprintf(fp, "seed,len,op,plays,wins,cov\n");
    for (size_t e = 0; e < state->seed_ops_cap; e++)
        for (int op = 0; op < TOTAL_OPERATORS; op++)
            if (state->seed_ops[e].plays[op])
                fprintf(fp, "%zu,%u,%d,%u,%u,%u\n", e, state->seed_ops[e].len, op,
                        state->seed_ops[e].plays[op], state->seed_ops[e].wins[op],
                        state->seed_ops[e].cov[op]);
    fclose(fp);
}

/* Mark a queue entry as fuzzed; returns 1 if this is its first visit. */
static uint8_t mark_seed_visited(mutator_state_t *state, uint32_t entry)
{
    if (entry >= state->visited_cap) {
        size_t cap = state->visited_cap ? state->visited_cap : 1024;
        while (cap <= entry)
            cap *= 2;
        uint8_t *grown = (uint8_t *)realloc(state->visited_seeds, cap);
        if (!grown)
            return 0;
        memset(grown + state->visited_cap, 0, cap - state->visited_cap);
        state->visited_seeds = grown;
        state->visited_cap   = cap;
    }
    uint8_t first = state->visited_seeds[entry] ? 0u : 1u;
    state->visited_seeds[entry] = 1u;
    return first;
}

/*
 * Did AFL++ run executions of its own after our last mutant, so that
 * trace_bits no longer holds the mutant's trace? Between two seeds AFL++
 * trims the next seed on its first visit and re-calibrates it if calibration
 * failed. Our mutant accounts for one execution, plus calibration runs of the
 * same input when it was queued (whose trace is still the mutant's). Extra
 * executions at a seed switch therefore mean a foreign trace, unless they
 * are explained by our mutant being queued and the new seed needing no trim.
 */
static uint8_t trace_is_foreign(mutator_state_t *state, const afl_snapshot_t *snap)
{
    if (!state->afl)
        return 0;
    uint8_t first_visit = mark_seed_visited(state, snap->current_entry);
    if (!state->has_pending_action || state->agg.total_execs == 0 ||
        snap->current_entry == state->agg.prev_entry)
        return 0;

    uint64_t extra = state->afl->fsrv.total_execs - state->execs_at_last_mutant;
    if (extra <= 1)
        return 0;

    uint8_t mutant_queued = (snap->queued_items > state->agg.prev_queued) ? 1u : 0u;
    uint8_t trim_possible = (first_visit && !state->afl->disable_trim) ? 1u : 0u;
    uint8_t recal = (state->afl->queue_cur && state->afl->queue_cur->cal_failed) ? 1u : 0u;
    if (mutant_queued && !trim_possible && !recal)
        return 0;
    return 1;
}

static uint16_t select_next_action(mutator_state_t *state)
{
    afl_snapshot_t snap;
    memset(&snap, 0, sizeof(snap));

    if (state->afl) {
        snap.trace_bits       = state->afl->fsrv.trace_bits;
        snap.bitmap_size      = state->afl->fsrv.map_size
                                ? (size_t)state->afl->fsrv.map_size
                                : AFL_BITMAP_BYTES;
        snap.saved_crashes    = state->afl->saved_crashes;
        snap.saved_hangs      = state->afl->saved_hangs;
        snap.current_entry    = state->afl->current_entry;
        snap.queued_items     = state->afl->queued_items;
        snap.cycles_wo_finds  = state->afl->cycles_wo_finds;
        snap.cur_seed_len     = state->afl->queue_cur ? state->afl->queue_cur->len : 0u;
        snap.cur_seed_exec_us = state->afl->queue_cur ? state->afl->queue_cur->exec_us : 0ULL;
        snap.trace_foreign    = trace_is_foreign(state, &snap);
    }

    /* Harvest shared-memory LAVA bug activations for the completed pending execution */
    if (state->has_pending_action) {
        uint8_t crash_now = (snap.saved_crashes > state->agg.prev_crashes) ? 1u : 0u;
        uint32_t prev_seed = (state->agg.total_execs == 0)
                             ? snap.current_entry
                             : state->agg.prev_entry;
        snap.found_new_bug = harvest_pending_lava_bugs(
            state, crash_now, prev_seed, state->agg.total_execs + 1ULL
        );
    }

    /* Compute deferred reward from previous single execution */
    float r_deferred = agg_compute_reward(&state->agg, &snap);

    /* Attribute completed execution feedback to preceding operator */
    if (state->has_pending_action) {
        agg_update_history(&state->agg, state->last_action);
        if (state->seed_ops_path[0] && state->last_action < TOTAL_OPERATORS) {
            struct seed_op_stats *so = seed_ops_at(state, state->agg.last_fuzzed_entry);
            if (so) {
                so->plays[state->last_action]++;
                so->wins[state->last_action] += (r_deferred > 0.0f) ? 1u : 0u;
                so->cov[state->last_action]  += (state->agg.last_delta_cov > 0u) ? 1u : 0u;
            }
        }
    }
    if (state->seed_ops_path[0] && state->afl) {
        struct seed_op_stats *so = seed_ops_at(state, snap.current_entry);
        if (so)
            so->len = snap.cur_seed_len;
    }

    /* Send non-zero yield / fault reward feedback to DL daemon if connected
     * (avoids 2M-3M redundant all-zero datagrams/hour while keeping exact round totals) */
    if (state->has_pending_action && state->dl_ipc && ipc_client_is_connected(state->dl_ipc)) {
        if (state->agg.last_delta_cov > 0U ||
            state->agg.last_found_crash > 0U ||
            state->agg.last_found_new_bug > 0U) {
            struct dl_reward_msg dl_rew;
            memset(&dl_rew, 0, sizeof(dl_rew));
            dl_rew.type          = MSG_DL_REWARD;
            dl_rew.seed_id       = state->agg.last_fuzzed_entry;
            dl_rew.delta_edges   = state->agg.last_delta_cov;
            dl_rew.found_crash   = state->agg.last_found_crash;
            dl_rew.found_new_bug = state->agg.last_found_new_bug;
            dl_rew.total_execs   = (uint32_t)state->agg.total_execs;
            ipc_client_send_dl_reward(state->dl_ipc, &dl_rew);
        }
    }

    /* Assemble 308-byte Schema v3 request message */
    struct mut_request_msg req;
    memset(&req, 0, sizeof(req));
    agg_build_mut_request(&state->agg, &snap, r_deferred, &req);

    if (state->ipc && ipc_client_is_connected(state->ipc)) {
        struct mut_response_msg resp;
        memset(&resp, 0, sizeof(resp));

        if (ipc_client_send_mut_req(state->ipc, &req) &&
            ipc_client_recv_mut_resp(state->ipc, &resp)) {
            if (resp.action < TOTAL_OPERATORS) {
                return resp.action;
            }
        }
    }

    return fallback_action();
}

/* -------------------------------------------------------------------------
 * AFL++ Custom Mutator hooks
 * ------------------------------------------------------------------------- */

mutator_state_t *afl_custom_init(afl_state_t *afl, unsigned int seed)
{
    srand(seed);

    /* ENV-10 Step 2: Parse and validate configured buffer limit */
    const char *size_env = getenv("MUTATOR_MAX_SIZE_BYTES");
    const char *size_env_name = "MUTATOR_MAX_SIZE_BYTES";
    if (!size_env) {
        size_env = getenv("AFL_CUSTOM_MUTATOR_MAX_SIZE");
        size_env_name = "AFL_CUSTOM_MUTATOR_MAX_SIZE";
    }

    size_t configured_limit = MUTATOR_DEFAULT_MAX_SIZE;
    if (!mutator_parse_max_size_str(size_env, &configured_limit)) {
        fprintf(stderr,
                "[mutator] ERROR: invalid %s='%s' (must be integer in [1, %lu])\n",
                size_env_name, size_env ? size_env : "",
                (unsigned long)MUTATOR_MAX_ALLOWED_SIZE);
        return NULL;
    }

    mutator_state_t *state = (mutator_state_t *)calloc(1, sizeof(mutator_state_t));
    if (!state) {
        perror("[mutator] calloc failed");
        return NULL;
    }

    state->afl                = afl;
    state->configured_limit   = configured_limit;
    state->allocated_capacity = configured_limit;
    state->max_size           = configured_limit;
    state->lava_shm_fd        = -1;
    state->start_monotonic_s  = monotonic_now_sec();

    const char *tgt_env = getenv("FUZZ_TARGET_NAME");
    strncpy(state->target_name, (tgt_env && tgt_env[0]) ? tgt_env : "unknown",
            sizeof(state->target_name) - 1);

    state->out_buf = (uint8_t *)malloc(state->allocated_capacity);
    if (!state->out_buf) {
        perror("[mutator] malloc out_buf failed");
        free(state);
        return NULL;
    }

    agg_init(&state->agg);

    /* ENV-3 Step 6: Configure reward mode (crash_only default vs generalized_fault) */
    const char *rmode_env = getenv("FUZZ_REWARD_MODE");
    if (rmode_env && strcmp(rmode_env, "generalized_fault") == 0) {
        agg_set_reward_mode(&state->agg, AGG_REWARD_GENERALIZED_FAULT);
    } else if (rmode_env && rmode_env[0] && strcmp(rmode_env, "crash_only") != 0) {
        fprintf(stderr,
                "[mutator] ERROR: unsupported FUZZ_REWARD_MODE='%s' "
                "(expected 'crash_only' or 'generalized_fault')\n",
                rmode_env);
        free(state->out_buf);
        free(state);
        return NULL;
    }

    /* Coverage term: log2(1 + d_cov) by default, original linear d_cov on request */
    const char *sol_env = getenv("FUZZ_OP_SEED_LOG");
    if (sol_env && *sol_env) {
        snprintf(state->seed_ops_path, sizeof(state->seed_ops_path), "%s", sol_env);
        fprintf(stderr, "[mutator] per-seed operator log: %s\n", state->seed_ops_path);
    }

    const char *cov_env = getenv("FUZZ_REWARD_COV");
    if (cov_env && strcmp(cov_env, "linear") == 0) {
        agg_set_cov_term(&state->agg, AGG_COV_LINEAR);
    } else if (cov_env && cov_env[0] && strcmp(cov_env, "log") != 0) {
        fprintf(stderr,
                "[mutator] ERROR: unsupported FUZZ_REWARD_COV='%s' (expected 'log' or 'linear')\n",
                cov_env);
        free(state->out_buf);
        free(state);
        return NULL;
    }
    fprintf(stderr, "[mutator] coverage reward term: %s\n",
            state->agg.cov_term == (uint8_t)AGG_COV_LINEAR ? "linear" : "log2(1+d)");

    /* Meta-learning extension: opt-in dense reward shaping (see aggregator.h) */
    const char *shaping_env = getenv("FUZZ_REWARD_SHAPING");
    if (shaping_env && strcmp(shaping_env, "dense") == 0) {
        agg_set_shaping(&state->agg, AGG_SHAPING_DENSE);
        const char *wh_env = getenv("FUZZ_SHAPING_W_HITCOUNT");
        const char *wl_env = getenv("FUZZ_SHAPING_W_LOCAL");
        agg_set_shaping_weights(&state->agg,
                                (wh_env && wh_env[0]) ? strtof(wh_env, NULL) : SHAPING_W_HITCOUNT,
                                (wl_env && wl_env[0]) ? strtof(wl_env, NULL) : SHAPING_W_LOCAL);
        fprintf(stderr, "[mutator] reward shaping: dense (w_hitcount=%.3f w_local=%.3f)\n",
                state->agg.w_hitcount, state->agg.w_local);
    } else if (shaping_env && shaping_env[0] && strcmp(shaping_env, "none") != 0) {
        fprintf(stderr,
                "[mutator] ERROR: unsupported FUZZ_REWARD_SHAPING='%s' (expected 'none' or 'dense')\n",
                shaping_env);
        free(state->out_buf);
        free(state);
        return NULL;
    }

    if (!init_lava_bug_channel(state)) {
        afl_custom_deinit(state);
        return NULL;
    }

    trace_collector_init();
    trace_begin(&state->trace_buf, 0);

    /* Skip socket connection in unit tests when MUTATOR_DISABLE_IPC=1 */
    const char *disable_ipc = getenv("MUTATOR_DISABLE_IPC");
    if (!disable_ipc || strcmp(disable_ipc, "1") != 0) {
        uint32_t ppo_timeout_ms = PPO_IPC_TIMEOUT_MS;
        const char *timeout_env = getenv("PPO_IPC_TIMEOUT_MS");
        if (!timeout_env)
            timeout_env = getenv("AFL_PPO_TIMEOUT_MS");
        if (timeout_env) {
            unsigned long parsed = strtoul(timeout_env, NULL, 10);
            if (parsed > 0 && parsed <= 600000UL)
                ppo_timeout_ms = (uint32_t)parsed;
        }

        const char *ppo_sock = getenv("AI_BRIDGE_SOCK");
        if (!ppo_sock || !ppo_sock[0])
            ppo_sock = DEFAULT_SOCKET_PATH;

        const char *dl_sock = getenv("DL_BRIDGE_SOCK");
        if (!dl_sock || !dl_sock[0])
            dl_sock = DL_SOCKET_PATH;

        state->ipc = ipc_client_init(ppo_sock, ppo_timeout_ms, 5);
        if (!ipc_client_is_connected(state->ipc)) {
            fprintf(stderr, "[mutator] ppo daemon not found — running in fallback mode\n");
        } else {
            fprintf(stderr, "[mutator] connected to ppo daemon at %s (timeout=%ums, max_size=%zub)\n",
                    ppo_sock, ppo_timeout_ms, state->configured_limit);
        }

        uint32_t dl_timeout_ms = DL_IPC_TIMEOUT_MS;
        const char *dl_timeout_env = getenv("DL_IPC_TIMEOUT_MS");
        if (dl_timeout_env) {
            unsigned long parsed_dl = strtoul(dl_timeout_env, NULL, 10);
            if (parsed_dl > 0 && parsed_dl <= 600000UL)
                dl_timeout_ms = (uint32_t)parsed_dl;
        }

        state->dl_ipc = ipc_client_init(dl_sock, dl_timeout_ms, 5);
        if (!ipc_client_is_connected(state->dl_ipc)) {
            fprintf(stderr, "[mutator] dl daemon not found — running in fallback mode\n");
        } else {
            fprintf(stderr, "[mutator] connected to dl daemon at %s (timeout=%ums)\n",
                    dl_sock, dl_timeout_ms);
        }
    }

    state->last_action        = 0;
    state->has_pending_action = 0;
    state->last_energy_scale  = 1.0f;

    return state;
}

uint8_t afl_custom_queue_new_entry(mutator_state_t *data,
                                   const uint8_t *filename_new_queue,
                                   const uint8_t *filename_orig_queue)
{
    (void)filename_orig_queue;

    if (!data || !data->afl || !data->afl->fsrv.trace_bits)
        return 0;

    uint32_t seed_id = 0;
    if (filename_new_queue) {
        const char *id_ptr = strstr((const char *)filename_new_queue, "id:");
        if (!id_ptr)
            id_ptr = strstr((const char *)filename_new_queue, "id_");
        if (id_ptr) {
            seed_id = (uint32_t)strtoul(id_ptr + 3, NULL, 10);
        } else if (data->afl->queued_items > 0) {
            seed_id = (uint32_t)(data->afl->queued_items - 1);
        }
    } else if (data->afl->queued_items > 0) {
        seed_id = (uint32_t)(data->afl->queued_items - 1);
    }

    size_t map_sz = data->afl->fsrv.map_size
                    ? (size_t)data->afl->fsrv.map_size
                    : AFL_BITMAP_BYTES;

    trace_begin(&data->trace_buf, seed_id);
    trace_extract_from_bitmap(&data->trace_buf, data->afl->fsrv.trace_bits, map_sz);

    char trace_path[TRACE_PATH_MAX];
    trace_flush(&data->trace_buf, trace_path, sizeof(trace_path));

    return 0;
}

uint8_t afl_custom_queue_get(mutator_state_t *data, const uint8_t *filename)
{
    (void)filename;

    if (!data || !data->afl)
        return 1;

    data->last_energy_scale = 1.0f;

    if (data->dl_ipc && ipc_client_is_connected(data->dl_ipc)) {
        uint32_t seed_id = data->afl->current_entry;

        char trace_path[TRACE_PATH_MAX];
        snprintf(trace_path, sizeof(trace_path), "%s/%u.trace", TRACE_DIR, seed_id);

        struct stat st;
        if (stat(trace_path, &st) != 0 && data->afl->fsrv.trace_bits) {
            size_t map_sz = data->afl->fsrv.map_size
                            ? (size_t)data->afl->fsrv.map_size
                            : AFL_BITMAP_BYTES;
            trace_begin(&data->trace_buf, seed_id);
            if (trace_extract_from_bitmap(&data->trace_buf, data->afl->fsrv.trace_bits, map_sz) > 0) {
                trace_flush(&data->trace_buf, trace_path, sizeof(trace_path));
            }
        }

        if (stat(trace_path, &st) == 0 && st.st_size >= (off_t)(2 * sizeof(uint32_t))) {
            struct trace_submit_msg sub_msg;
            memset(&sub_msg, 0, sizeof(sub_msg));
            sub_msg.type    = MSG_TRACE_SUBMIT;
            sub_msg.seed_id = seed_id;
            strncpy(sub_msg.trace_path, trace_path, sizeof(sub_msg.trace_path) - 1);

            struct trace_score_msg score_msg;
            memset(&score_msg, 0, sizeof(score_msg));

            if (ipc_client_send_trace_submit(data->dl_ipc, &sub_msg) &&
                ipc_client_recv_trace_score(data->dl_ipc, &score_msg)) {
                (void)update_dl_energy_scale(data, score_msg.q_value);
                return score_msg.accept;
            }
        } else {
            return 1;
        }
    }

    if (data->ipc && ipc_client_is_connected(data->ipc)) {
        struct seed_query_msg query;
        memset(&query, 0, sizeof(query));
        query.type      = MSG_SEED_QUERY;
        query.seed_id   = data->afl->current_entry;
        query.trace_len = 1;
        query.steps[0].edge_id       = 0x0001;
        query.steps[0].hit_count_bin = 1;
        query.steps[0].fault_flags   = 0;

        struct seed_verdict_msg verd;
        memset(&verd, 0, sizeof(verd));

        if (ipc_client_send_seed_query(data->ipc, &query) &&
            ipc_client_recv_seed_verd(data->ipc, &verd)) {
            return verd.accept;
        }
    }

    return 1;
}

uint32_t afl_custom_fuzz_count(mutator_state_t *data, const uint8_t *buf, size_t buf_size)
{
    (void)buf;
    (void)buf_size;

    if (!data || !data->afl)
        return 256U;

    uint32_t base_max = data->afl->stage_max ? data->afl->stage_max : 256U;
    if (!data->dl_ipc || !ipc_client_is_connected(data->dl_ipc))
        return base_max;

    double scaled = (double)base_max * (double)data->last_energy_scale;
    if (scaled < 16.0)
        scaled = 16.0;
    else if (scaled > 4096.0)
        scaled = 4096.0;
    return (uint32_t)scaled;
}

size_t afl_custom_fuzz(mutator_state_t *data, uint8_t *buf, size_t buf_size,
                       uint8_t **out_buf, uint8_t *add_buf,
                       size_t add_buf_size, size_t max_size)
{
    if (!out_buf)
        return 0;

    if (!data || !data->out_buf) {
        *out_buf = NULL;
        return 0;
    }

    /* ENV-10 Step 4: Compute effective_max BEFORE copying or querying PPO/DL */
    size_t effective_max = data->configured_limit;
    if (data->allocated_capacity < effective_max)
        effective_max = data->allocated_capacity;
    if (max_size < effective_max)
        effective_max = max_size;

    if (!buf || buf_size == 0U || effective_max == 0U) {
        data->skipped_empty_count++;
        *out_buf = NULL;
        return 0;
    }

    /* Reject oversized seeds explicitly without silent truncation and without
     * sampling a phantom PPO action or disturbing pending reward feedback! */
    if (buf_size > effective_max) {
        data->skipped_oversize_count++;
        if (data->skipped_oversize_count == 1ULL ||
            (data->skipped_oversize_count % 1000ULL) == 0ULL) {
            fprintf(stderr,
                    "[mutator] skipping oversized seed (%zu bytes > effective_max %zu; "
                    "skipped=%llu)\n",
                    buf_size, effective_max,
                    (unsigned long long)data->skipped_oversize_count);
        }
        *out_buf = NULL;
        return 0;
    }

    /* Copy the complete eligible seed verbatim (zero truncation) */
    memcpy(data->out_buf, buf, buf_size);

    /* Query PPO synchronously (processes deferred feedback from previous valid run) */
    uint16_t chosen_op       = select_next_action(data);
    data->last_action        = chosen_op;
    data->has_pending_action = 1u;
    data->execs_at_last_mutant = data->afl ? data->afl->fsrv.total_execs : 0ULL;

    size_t mutated_len = mutate_apply(chosen_op,
                                      data->out_buf, buf_size,
                                      add_buf, add_buf_size,
                                      effective_max);
    if (mutated_len > effective_max)
        mutated_len = effective_max;
    if (mutated_len == 0U) {
        *out_buf = NULL;
        return 0;
    }

    /* Prepare per-execution LAVA SHM bug observation slot */
    data->last_mutated_len = mutated_len;
    reset_lava_shm_for_exec(data);

    *out_buf = data->out_buf;
    return mutated_len;
}

void afl_custom_deinit(mutator_state_t *data)
{
    if (!data)
        return;

    /* Harvest any final execution's LAVA bug triggers before teardown */
    if (data->has_pending_action && data->lava_shm) {
        uint8_t crash_now = (data->afl && data->afl->saved_crashes > data->agg.prev_crashes)
                            ? 1u : 0u;
        uint32_t prev_seed = data->agg.prev_entry;
        (void)harvest_pending_lava_bugs(data, crash_now, prev_seed,
                                        data->agg.total_execs + 1ULL);
    }

    fprintf(stderr, "[mutator] reward summary: decisions=%llu nonzero=%llu shaped=%llu "
            "crash/timeout maps not counted=%llu foreign traces not counted=%llu\n",
            (unsigned long long)data->agg.total_execs,
            (unsigned long long)data->agg.nonzero_reward_execs,
            (unsigned long long)data->agg.shaped_reward_execs,
            (unsigned long long)data->agg.simplified_map_execs,
            (unsigned long long)data->agg.foreign_trace_execs);

    if (data->bug_events_fp) {
        fflush(data->bug_events_fp);
        fclose(data->bug_events_fp);
        data->bug_events_fp = NULL;
    }
    if (data->lava_shm) {
        munmap(data->lava_shm, sizeof(lava_bug_shm_t));
        data->lava_shm = NULL;
    }
    if (data->lava_shm_fd >= 0) {
        close(data->lava_shm_fd);
        data->lava_shm_fd = -1;
    }

    seed_ops_dump(data);
    free(data->seed_ops);
    free(data->valid_bug_bits);
    free(data->seen_bug_bits);
    free(data->visited_seeds);

    if (data->ipc)
        ipc_client_close(data->ipc);
    if (data->dl_ipc)
        ipc_client_close(data->dl_ipc);
    trace_free(&data->trace_buf);
    free(data->out_buf);
    free(data);
}

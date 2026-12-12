/*
 * modbus_server.c – Modbus RTU Server protocol engine
 *
 * Adapted from Zephyr RTOS (zephyr-upstream/subsys/modbus/modbus_server.c)
 * and uC/Modbus for standalone fuzzing.
 *
 * Implements full server frame parsing, function-code execution,
 * exception responses, and protocol invariant assertions (basePaper §III-B).
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "zephyr_compat.h"

/* ===========================================================================
 * Diagnostic / statistics counters
 * ========================================================================= */

void modbus_reset_stats(struct modbus_context *ctx)
{
    ctx->mbs_msg_ctr = 0;
    ctx->mbs_crc_err_ctr = 0;
    ctx->mbs_except_ctr = 0;
    ctx->mbs_server_msg_ctr = 0;
    ctx->mbs_noresp_ctr = 0;
}

static inline void update_msg_ctr(struct modbus_context *ctx)        { ctx->mbs_msg_ctr++; }
static inline void update_crcerr_ctr(struct modbus_context *ctx)     { ctx->mbs_crc_err_ctr++; }
static inline void update_excep_ctr(struct modbus_context *ctx)      { ctx->mbs_except_ctr++; }
static inline void update_server_msg_ctr(struct modbus_context *ctx) { ctx->mbs_server_msg_ctr++; }
static inline void update_noresp_ctr(struct modbus_context *ctx)     { ctx->mbs_noresp_ctr++; }

/* ===========================================================================
 * Exception response generator
 * ========================================================================= */

static void mbs_exception_rsp(struct modbus_context *ctx, uint8_t excep_code)
{
    const uint8_t excep_bit = 0x80U;

    LOG_INF("FC 0x%02x Error 0x%02x", ctx->rx_adu.fc, excep_code);
    update_excep_ctr(ctx);

    ctx->tx_adu.fc |= excep_bit;
    ctx->tx_adu.data[0] = excep_code;
    ctx->tx_adu.length = 1U;
}

/* ===========================================================================
 * FC 01 (0x01): Read Coils
 * ========================================================================= */

static bool mbs_fc01_coil_read(struct modbus_context *ctx)
{
    const uint16_t coils_limit = 2000U;
    const uint8_t  request_len = 4U;
    uint8_t *presp;
    bool coil_state;
    int err;
    uint16_t coil_addr;
    uint16_t coil_qty;
    uint16_t num_bytes;
    uint8_t bit_mask;
    uint16_t coil_cntr;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->coil_rd == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    coil_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    coil_qty  = sys_get_be16(&ctx->rx_adu.data[2]);

    if (coil_qty == 0U || coil_qty > coils_limit) {
        LOG_ERR("Number of coils limit exceeded: %u", coil_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    num_bytes = (uint16_t)(((coil_qty - 1U) / 8U) + 1U);
    ctx->tx_adu.length = num_bytes + 1U;
    ctx->tx_adu.data[0] = (uint8_t)num_bytes;

    presp = &ctx->tx_adu.data[1];
    memset(presp, 0, num_bytes);

    bit_mask = 0x01U;
    coil_cntr = 0U;

    while (coil_cntr < coil_qty) {
        err = ctx->mbs_user_cb->coil_rd(coil_addr + coil_cntr, &coil_state);
        if (err != 0) {
            LOG_INF("Coil address not supported: %u", coil_addr + coil_cntr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }

        if (coil_state) {
            *presp |= bit_mask;
        }

        bit_mask <<= 1U;
        if (bit_mask == 0U) {
            bit_mask = 0x01U;
            presp++;
        }
        coil_cntr++;
    }

    return true;
}

/* ===========================================================================
 * FC 02 (0x02): Read Discrete Inputs
 * ========================================================================= */

static bool mbs_fc02_di_read(struct modbus_context *ctx)
{
    const uint16_t di_limit = 2000U;
    const uint8_t  request_len = 4U;
    uint8_t *presp;
    bool di_state;
    int err;
    uint16_t di_addr;
    uint16_t di_qty;
    uint16_t num_bytes;
    uint8_t bit_mask;
    uint16_t di_cntr;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->discrete_input_rd == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    di_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    di_qty  = sys_get_be16(&ctx->rx_adu.data[2]);

    if (di_qty == 0U || di_qty > di_limit) {
        LOG_ERR("Number of DI limit exceeded: %u", di_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    num_bytes = (uint16_t)(((di_qty - 1U) / 8U) + 1U);
    ctx->tx_adu.length = num_bytes + 1U;
    ctx->tx_adu.data[0] = (uint8_t)num_bytes;

    presp = &ctx->tx_adu.data[1];
    memset(presp, 0, num_bytes);

    bit_mask = 0x01U;
    di_cntr = 0U;

    while (di_cntr < di_qty) {
        err = ctx->mbs_user_cb->discrete_input_rd(di_addr + di_cntr, &di_state);
        if (err != 0) {
            LOG_INF("DI address not supported: %u", di_addr + di_cntr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }

        if (di_state) {
            *presp |= bit_mask;
        }

        bit_mask <<= 1U;
        if (bit_mask == 0U) {
            bit_mask = 0x01U;
            presp++;
        }
        di_cntr++;
    }

    return true;
}

/* ===========================================================================
 * FC 03 (0x03): Read Holding Registers
 * ========================================================================= */

static bool mbs_fc03_hreg_read(struct modbus_context *ctx)
{
    const uint16_t regs_limit = 125U;
    const uint8_t  request_len = 4U;
    uint8_t *presp;
    int err;
    uint16_t reg_addr;
    uint16_t reg_qty;
    uint16_t num_bytes;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->holding_reg_rd == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    reg_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    reg_qty  = sys_get_be16(&ctx->rx_adu.data[2]);

    if (reg_qty == 0U || reg_qty > regs_limit) {
        LOG_ERR("Number of registers limit exceeded: %u", reg_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    num_bytes = (uint16_t)(reg_qty * sizeof(uint16_t));
    ctx->tx_adu.length = num_bytes + 1U;
    ctx->tx_adu.data[0] = (uint8_t)num_bytes;

    presp = &ctx->tx_adu.data[1];
    while (reg_qty > 0U) {
        uint16_t reg;
        err = ctx->mbs_user_cb->holding_reg_rd(reg_addr, &reg);
        if (err != 0) {
            LOG_INF("Holding register address not supported: %u", reg_addr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }

        sys_put_be16(reg, presp);
        presp += sizeof(uint16_t);
        reg_addr++;
        reg_qty--;
    }

    return true;
}

/* ===========================================================================
 * FC 04 (0x04): Read Input Registers
 * ========================================================================= */

static bool mbs_fc04_inreg_read(struct modbus_context *ctx)
{
    const uint16_t regs_limit = 125U;
    const uint8_t  request_len = 4U;
    uint8_t *presp;
    int err;
    uint16_t reg_addr;
    uint16_t reg_qty;
    uint16_t num_bytes;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->input_reg_rd == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    reg_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    reg_qty  = sys_get_be16(&ctx->rx_adu.data[2]);

    if (reg_qty == 0U || reg_qty > regs_limit) {
        LOG_ERR("Number of registers limit exceeded: %u", reg_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    num_bytes = (uint16_t)(reg_qty * sizeof(uint16_t));
    ctx->tx_adu.length = num_bytes + 1U;
    ctx->tx_adu.data[0] = (uint8_t)num_bytes;

    presp = &ctx->tx_adu.data[1];
    while (reg_qty > 0U) {
        uint16_t reg;
        err = ctx->mbs_user_cb->input_reg_rd(reg_addr, &reg);
        if (err != 0) {
            LOG_INF("Input register address not supported: %u", reg_addr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }

        sys_put_be16(reg, presp);
        presp += sizeof(uint16_t);
        reg_addr++;
        reg_qty--;
    }

    return true;
}

/* ===========================================================================
 * FC 05 (0x05): Write Single Coil
 * ========================================================================= */

static bool mbs_fc05_coil_write(struct modbus_context *ctx)
{
    const uint8_t request_len = 4U;
    const uint8_t response_len = 4U;
    bool coil_state;
    int err;
    uint16_t coil_addr;
    uint16_t coil_val;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->coil_wr == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    coil_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    coil_val  = sys_get_be16(&ctx->rx_adu.data[2]);

#if PLANTED_FAULTS
    /* Planted (not in Zephyr): Table III AssertionViolation SIGABRT(6) */
    __ASSERT(coil_addr < 1000U,
             "ModbusStack: Memory address out of bounds in FC05: 0x%04x", coil_addr);
#endif

    if (coil_val == MODBUS_COIL_ON_CODE) {
        coil_state = true;
    } else if (coil_val == MODBUS_COIL_OFF_CODE) {
        coil_state = false;
    } else {
        LOG_ERR("Wrong coil value: 0x%04x", coil_val);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    err = ctx->mbs_user_cb->coil_wr(coil_addr, coil_state);
    if (err != 0) {
        LOG_INF("Coil address not supported: %u", coil_addr);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
        return true;
    }

    ctx->tx_adu.length = response_len;
    memcpy(ctx->tx_adu.data, ctx->rx_adu.data, response_len);
    return true;
}

/* ===========================================================================
 * FC 06 (0x06): Write Single Holding Register
 * ========================================================================= */

static bool mbs_fc06_hreg_write(struct modbus_context *ctx)
{
    const uint8_t request_len = 4U;
    const uint8_t response_len = 4U;
    int err;
    uint16_t reg_addr;
    uint16_t reg_val;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->holding_reg_wr == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    reg_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    reg_val  = sys_get_be16(&ctx->rx_adu.data[2]);

#if PLANTED_FAULTS
    /* Planted (not in Zephyr): Table III AssertionViolation SIGABRT(6) */
    __ASSERT(reg_addr < 1000U,
             "ModbusStack: Memory address out of bounds in FC06: 0x%04x", reg_addr);
#endif

    err = ctx->mbs_user_cb->holding_reg_wr(reg_addr, reg_val);
    if (err != 0) {
        LOG_INF("Holding register address not supported: %u", reg_addr);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
        return true;
    }

    ctx->tx_adu.length = response_len;
    memcpy(ctx->tx_adu.data, ctx->rx_adu.data, response_len);
    return true;
}

/* ===========================================================================
 * FC 08 (0x08): Diagnostics
 * ========================================================================= */

static bool mbs_fc08_diagnostics(struct modbus_context *ctx)
{
    const uint8_t request_len = 4U;
    const uint8_t response_len = 4U;
    uint16_t subf;
    uint16_t data;

    if (ctx->rx_adu.length != request_len) {
        LOG_ERR("Wrong request length");
        return false;
    }

    subf = sys_get_be16(&ctx->rx_adu.data[0]);
    data = sys_get_be16(&ctx->rx_adu.data[2]);

    ctx->tx_adu.length = response_len;
    sys_put_be16(subf, &ctx->tx_adu.data[0]);

    switch (subf) {
    case MODBUS_FC08_SUBF_QUERY:
        sys_put_be16(data, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_CLR_CTR:
        modbus_reset_stats(ctx);
        sys_put_be16(0U, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_BUS_MSG_CTR:
        sys_put_be16(ctx->mbs_msg_ctr, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_BUS_CRC_CTR:
        sys_put_be16(ctx->mbs_crc_err_ctr, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_BUS_EXCEPT_CTR:
        sys_put_be16(ctx->mbs_except_ctr, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_SERVER_MSG_CTR:
        sys_put_be16(ctx->mbs_server_msg_ctr, &ctx->tx_adu.data[2]);
        break;
    case MODBUS_FC08_SUBF_SERVER_NO_RESP_CTR:
        sys_put_be16(ctx->mbs_noresp_ctr, &ctx->tx_adu.data[2]);
        break;
    default:
        LOG_ERR("Sub-function 0x%04x not implemented", subf);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        break;
    }

    return true;
}

/* ===========================================================================
 * FC 15 (0x0F): Write Multiple Coils
 * ========================================================================= */

static bool mbs_fc15_coils_write(struct modbus_context *ctx)
{
    const uint16_t coils_limit = 2000U;
    const uint8_t  request_len = 6U;
    const uint8_t  response_len = 4U;
    uint8_t temp = 0U;
    int err;
    uint16_t coil_addr;
    uint16_t coil_qty;
    uint16_t num_bytes;
    uint16_t coil_cntr;
    uint8_t data_ix;
    bool coil_state;

    if (ctx->rx_adu.length < request_len) {
        LOG_ERR("Wrong request length %u", ctx->rx_adu.length);
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->coil_wr == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    coil_addr = sys_get_be16(&ctx->rx_adu.data[0]);
    coil_qty  = sys_get_be16(&ctx->rx_adu.data[2]);
    num_bytes = ctx->rx_adu.data[4];

#if PLANTED_FAULTS
    /* Planted (not in Zephyr): Table III AssertionViolation SIGABRT(6) */
    __ASSERT(coil_addr < 1000U,
             "ModbusStack: Memory address out of bounds in FC15: 0x%04x", coil_addr);
#endif

    if (coil_qty == 0U || coil_qty > coils_limit) {
        LOG_ERR("Number of coils limit exceeded: %u", coil_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    if (((((coil_qty - 1U) / 8U) + 1U) != num_bytes) ||
        (ctx->rx_adu.length != (num_bytes + 5U))) {
        LOG_ERR("Mismatch in the number of coils");
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    coil_cntr = 0U;
    data_ix = 5U;
    while (coil_cntr < coil_qty) {
        if ((coil_cntr % 8U) == 0U) {
            temp = ctx->rx_adu.data[data_ix++];
        }

        coil_state = (temp & 0x01U) ? true : false;
        err = ctx->mbs_user_cb->coil_wr(coil_addr + coil_cntr, coil_state);
        if (err != 0) {
            LOG_INF("Coil address not supported: %u", coil_addr + coil_cntr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }

        temp >>= 1U;
        coil_cntr++;
    }

    ctx->tx_adu.length = response_len;
    sys_put_be16(coil_addr, &ctx->tx_adu.data[0]);
    sys_put_be16(coil_qty,  &ctx->tx_adu.data[2]);
    return true;
}

/* ===========================================================================
 * FC 16 (0x10): Write Multiple Holding Registers
 * ========================================================================= */

static bool mbs_fc16_hregs_write(struct modbus_context *ctx)
{
    const uint16_t regs_limit = 125U;
    const uint8_t  request_len = 6U;
    const uint8_t  response_len = 4U;
    uint8_t *prx_data;
    int err;
    uint16_t reg_addr;
    uint16_t reg_qty;
    uint16_t num_bytes;

    if (ctx->rx_adu.length < request_len) {
        LOG_ERR("Wrong request length %u", ctx->rx_adu.length);
        return false;
    }

    if (ctx->mbs_user_cb == NULL || ctx->mbs_user_cb->holding_reg_wr == NULL) {
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        return true;
    }

    reg_addr  = sys_get_be16(&ctx->rx_adu.data[0]);
    reg_qty   = sys_get_be16(&ctx->rx_adu.data[2]);
    num_bytes = ctx->rx_adu.data[4];

#if PLANTED_FAULTS
    /* Planted (not in Zephyr): Table III AssertionViolation SIGABRT(6) */
    __ASSERT(reg_addr < 1000U,
             "ModbusStack: Memory address out of bounds in FC16: 0x%04x", reg_addr);
#endif

    if (reg_qty == 0U || reg_qty > regs_limit) {
        LOG_ERR("Number of registers limit exceeded: %u", reg_qty);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    if ((ctx->rx_adu.length - 5U) != num_bytes ||
        (num_bytes / reg_qty) != sizeof(uint16_t)) {
        LOG_ERR("Mismatch in the number of registers / bytes");
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_VAL);
        return true;
    }

    prx_data = &ctx->rx_adu.data[5];
    for (uint16_t reg_cntr = 0U; reg_cntr < reg_qty; reg_cntr++) {
        uint16_t addr = reg_addr + reg_cntr;
        uint16_t reg_val = sys_get_be16(prx_data);
        prx_data += sizeof(uint16_t);

        err = ctx->mbs_user_cb->holding_reg_wr(addr, reg_val);
        if (err != 0) {
            LOG_INF("Holding register address not supported: %u", addr);
            mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_DATA_ADDR);
            return true;
        }
    }

    ctx->tx_adu.length = response_len;
    sys_put_be16(reg_addr, &ctx->tx_adu.data[0]);
    sys_put_be16(reg_qty,  &ctx->tx_adu.data[2]);
    return true;
}

/* ===========================================================================
 * Main Modbus Server Handler Dispatcher
 * ========================================================================= */

bool modbus_server_handler(struct modbus_context *ctx)
{
    bool send_reply = false;
    uint8_t addr = ctx->rx_adu.unit_id;
    uint8_t fc = ctx->rx_adu.fc;

    update_msg_ctr(ctx);

    if (ctx->rx_adu_err != 0) {
        update_noresp_ctr(ctx);
        if (ctx->rx_adu_err == -EIO) {
            update_crcerr_ctr(ctx);
        }
        return false;
    }

    if (addr != 0U && addr != ctx->unit_id) {
        LOG_DBG("Unit ID doesn't match: received %u != local %u", addr, ctx->unit_id);
        update_noresp_ctr(ctx);
        return false;
    }

    /* Prepare response header */
    ctx->tx_adu.unit_id = addr;
    ctx->tx_adu.fc = fc;

    update_server_msg_ctr(ctx);

    switch (fc) {
    case MODBUS_FC01_COIL_RD:
        send_reply = mbs_fc01_coil_read(ctx);
        break;
    case MODBUS_FC02_DI_RD:
        send_reply = mbs_fc02_di_read(ctx);
        break;
    case MODBUS_FC03_HOLDING_REG_RD:
        send_reply = mbs_fc03_hreg_read(ctx);
        break;
    case MODBUS_FC04_IN_REG_RD:
        send_reply = mbs_fc04_inreg_read(ctx);
        break;
    case MODBUS_FC05_COIL_WR:
        send_reply = mbs_fc05_coil_write(ctx);
        break;
    case MODBUS_FC06_HOLDING_REG_WR:
        send_reply = mbs_fc06_hreg_write(ctx);
        break;
    case MODBUS_FC08_DIAGNOSTICS:
        send_reply = mbs_fc08_diagnostics(ctx);
        break;
    case MODBUS_FC15_COILS_WR:
        send_reply = mbs_fc15_coils_write(ctx);
        break;
    case MODBUS_FC16_HOLDING_REGS_WR:
        send_reply = mbs_fc16_hregs_write(ctx);
        break;
    default:
        LOG_ERR("Function code 0x%02x not implemented", fc);
        mbs_exception_rsp(ctx, MODBUS_EXC_ILLEGAL_FC);
        send_reply = true;
        break;
    }

    if (addr == 0U) {
        /* Broadcast address: execute command but suppress reply */
        send_reply = false;
    }

    if (!send_reply) {
        update_noresp_ctr(ctx);
    }

    return send_reply;
}

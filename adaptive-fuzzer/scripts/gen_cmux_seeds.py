#!/usr/bin/env python3
"""Generate the initial CMUX seed corpus (corpus/cmux_seeds/).

Each seed is a harness input for targets/cmux/harness_cmux.c:
    byte 0   control flags (CTRL_* in harness_cmux.c)
    byte 1   RX chunk size (byte % 65, 0 = whole stream)
    byte 2.. bytes received from the modem: 3GPP TS 27.010 basic-option frames
             F9 | address | control | length (1-2 bytes) | data | FCS | F9

FCS values are computed exactly as zephyr v3.7.0 modem_cmux.c does
(crc8, polynomial 0xE0, init 0xFF, reflected), so the seeds stay valid even
when the target is built with -DCMUX_FCS_BYPASS=0.

No seed's first frame is a non-UIH frame with data: in v3.7.0 that input
dereferences a NULL frame.data (see Mod M.3 in modem_cmux.c), and AFL++
refuses crashing seeds.

Usage: gen_cmux_seeds.py [out_dir]   (default: corpus/cmux_seeds)
"""
from __future__ import annotations

import os
import sys

# Harness control flags
CONNECT, OPEN1, OPEN2, APP_TX, TIMERS, DISCONNECT, APP_RX, CLOSE1 = (
    0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80)

# Frame types (modem_cmux.c)
SABM, UA, DM, DISC, UIH, UI = 0x2F, 0x63, 0x0F, 0x43, 0xEF, 0x03
# Control-channel command types (6-bit values)
CMD_CLD, CMD_MSC, CMD_FCON, CMD_FCOFF, CMD_TEST, CMD_PN = 0x30, 0x38, 0x28, 0x18, 0x08, 0x20


def crc8_reflected(data: bytes, init: int = 0xFF, poly: int = 0xE0) -> int:
    crc = init
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ poly if crc & 1 else crc >> 1
    return crc & 0xFF


def frame(dlci: int, ftype: int, data: bytes = b"", cr: int = 1, pf: int = 1) -> bytes:
    addr = 0x01 | (cr << 1) | (dlci << 2)
    ctrl = ftype | (pf << 4)
    n = len(data)
    length = bytes([0x01 | (n << 1)]) if n <= 127 else bytes([(n << 1) & 0xFE, n >> 7])
    header = bytes([addr, ctrl]) + length
    fcs = crc8_reflected(header)
    fcs = 0xFF - fcs if ftype == UIH else 0xFF - crc8_reflected(data, init=fcs)
    return b"\xF9" + header + data + bytes([fcs & 0xFF]) + b"\xF9"


def command(cmd: int, value: bytes = b"", cr: int = 1) -> bytes:
    """Control-channel command carried in a UIH frame on DLCI 0."""
    return bytes([0x01 | (cr << 1) | (cmd << 2), 0x01 | (len(value) << 1)]) + value


def seed(ctrl: int, chunk: int, *frames: bytes) -> bytes:
    return bytes([ctrl, chunk]) + b"".join(frames)


SEEDS = {
    # Host connects and opens both channels; modem acknowledges, then sends data.
    "connect_open_data.bin": seed(
        CONNECT | OPEN1 | OPEN2 | APP_RX | APP_TX, 0,
        frame(0, UA), frame(1, UA), frame(2, UA),
        frame(1, UIH, b"\r\nOK\r\n", pf=0), frame(2, UIH, b"~\xff\x7d\x23\xc0\x21~", pf=0)),
    # Modem-initiated connection and channel open, data, then channel close.
    "modem_initiated.bin": seed(
        0x00, 7,
        frame(0, SABM), frame(1, SABM),
        frame(1, UIH, b"RING\r\n", pf=0), frame(1, DISC)),
    # Control-channel commands after connect: MSC, FCOFF, FCON.
    "control_commands.bin": seed(
        CONNECT | OPEN1 | APP_TX, 0,
        frame(0, UA), frame(1, UA),
        frame(0, UIH, command(CMD_MSC, b"\x07\x0D"), pf=0),
        frame(0, UIH, command(CMD_FCOFF), pf=0),
        frame(0, UIH, command(CMD_FCON), pf=0)),
    # Host disconnect with retransmission timers; modem answers CLD.
    "disconnect_timers.bin": seed(
        CONNECT | TIMERS | DISCONNECT, 4,
        frame(0, UA),
        frame(0, UIH, command(CMD_CLD, cr=0), pf=0),
        frame(0, UIH, command(CMD_CLD), pf=0)),
    # Channel close handshake.
    "close_dlci.bin": seed(
        CONNECT | OPEN1 | CLOSE1 | APP_RX, 3,
        frame(0, UA), frame(1, UA),
        frame(1, UIH, b"+CSQ: 20,99\r\n", pf=0), frame(1, UA)),
    # Two-byte length field and a frame longer than the 128-byte receive buffer.
    "long_frame.bin": seed(
        CONNECT | OPEN1 | APP_RX, 0,
        frame(0, UA), frame(1, UA),
        frame(1, UIH, bytes(range(32, 127)) * 2, pf=0)),
    # Unknown command, DM response and resynchronisation on repeated flags.
    "unknown_and_resync.bin": seed(
        CONNECT | OPEN2, 1,
        frame(0, UA), b"\xF9\xF9\xF9",
        frame(0, UIH, command(CMD_TEST, b"\x55\xAA"), pf=0),
        frame(2, DM), frame(2, UA)),
}


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "..", "corpus", "cmux_seeds")
    os.makedirs(out_dir, exist_ok=True)
    for name, data in SEEDS.items():
        assert len(data) <= 2 + 1024, name
        with open(os.path.join(out_dir, name), "wb") as f:
            f.write(data)
        print(f"{name:28s} {len(data):4d} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())

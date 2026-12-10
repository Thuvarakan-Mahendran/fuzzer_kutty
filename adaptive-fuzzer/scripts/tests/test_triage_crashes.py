"""Unit tests for the pure helpers in triage_crashes.py (no qemu/gdb needed)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import triage_crashes as t  # noqa: E402

GDB_SEGV = (
    "Program received signal SIGSEGV, Segmentation fault.\n"
    "0x00011234 in memcpy ()\n"
    "#0  0x00011234 in memcpy ()\n"
    "#1  0x00010f00 in uart_rx (len=5) at targets/uart/uart_async_rx.c:211\n"
    "#2  0x00010a00 in main (argc=2, argv=0x1) at targets/uart/harness_uart.c:60\n"
    "pc             0x11234             0x11234\n"
)


def test_parse_crash_name():
    n = "id:000001,sig:11,src:000160,time:11147,execs:54367,op:havoc,rep:2"
    assert t.parse_crash_name(n) == {"sig": 11, "time_ms": 11147}
    assert t.parse_crash_name("README.txt") == {"sig": None, "time_ms": None}


def test_parse_gdb_output_and_bug_key_attributes_to_target_frame():
    g = t.parse_gdb_output(GDB_SEGV)
    assert g["signal"] == "SIGSEGV"
    assert [f["func"] for f in g["frames"]] == ["memcpy", "uart_rx", "main"]
    assert g["pc"] == "0x11234"
    key = t.bug_key(g["signal"], g["frames"], t.TARGET_SOURCES["uart"])
    # fault is inside libc memcpy -> attributed to the calling target function
    assert key == {"signal": "SIGSEGV", "function": "uart_rx",
                   "location": "uart_async_rx.c:211", "in_target_code": True}


def test_bug_key_without_target_frame_uses_top_frame():
    key = t.bug_key("SIGABRT", [{"func": "abort", "file": None, "line": None}], t.TARGET_SOURCES["modbus"])
    assert key["function"] == "abort" and key["in_target_code"] is False


def test_exit_without_signal_is_not_reproduced():
    g = t.parse_gdb_output("[Inferior 1 (process 1) exited normally]\nNo stack.\n")
    assert g["signal"] is None and g["exited"] is True


def test_assert_classification_and_message():
    err = "[MODBUS_ASSERT] modbus_server.c:383: ModbusStack: out of bounds\n"
    assert t.classify_fault("SIGABRT", err) == "Assertion violation"
    assert t.extract_assert_message("x\n" + err + "y") == err.strip()
    assert t.classify_fault("SIGABRT", "") == "Abort"
    assert t.classify_fault("SIGSEGV", "") == "Invalid memory access"


def test_sample_evenly_keeps_first_and_limit():
    items = list(range(100))
    s = t.sample_evenly(items, 10)
    assert s[0] == 0 and len(s) <= 11 and s == sorted(s)
    assert t.sample_evenly([1, 2, 3], 5) == [1, 2, 3]


def test_list_crashes_sorted_by_time(tmp_path):
    d = tmp_path / "default" / "crashes"
    d.mkdir(parents=True)
    (d / "README.txt").write_text("x")
    (d / "id:000001,sig:06,src:1,time:900,execs:5").write_text("b")
    (d / "id:000000,sig:11,src:1,time:100,execs:1").write_text("a")
    rows = t.list_crashes(t.find_crash_dir(str(tmp_path)))
    assert [r["time_ms"] for r in rows] == [100, 900]
    assert [r["sig"] for r in rows] == [11, 6]

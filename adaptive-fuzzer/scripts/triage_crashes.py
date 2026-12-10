#!/usr/bin/env python3
"""
triage_crashes.py — Replay saved AFL++ crashes under qemu-user + GDB and group them
into distinct bugs (embedded targets: modbus/uart on ARM / RISC-V).

Why: AFL++'s `saved_crashes` counts one crash per distinct coverage path, which
over-counts (many paths, one bug). The paper counts *confirmed* bugs after manual GDB
triage. This script automates that:

  1. For every (sampled) file in <out>/default/crashes, run the cross binary under
     `qemu-arm` / `qemu-riscv64` with the GDB stub (`-g PORT`).
  2. Attach `gdb-multiarch`, continue, and read the stop signal + backtrace.
  3. Bug key = signal + topmost stack frame inside the *target's own source files*
     (function + file:line). A fault inside libc (e.g. memcpy) is attributed to the
     target function that called it.
  4. Crashes with the same key are ONE distinct bug. Crashes that do not reproduce
     under qemu-user are reported separately (never silently dropped).

Output: <out>/evaluation/crash_triage.json (or --output).

If qemu-user / gdb-multiarch are unavailable the script falls back to grouping by
the `sig:NN` in AFL++ crash file names (method = "signal_only", coarse).

Usage:
  triage_crashes.py --out-dir <campaign_dir> --binary build/arm/fuzzer_modbus_arm --arch arm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Source files that make up each target (see Makefile MODBUS_SRCS / UART_SRCS).
TARGET_SOURCES: Dict[str, Tuple[str, ...]] = {
    "modbus": ("modbus_rtu.c", "modbus_server.c", "harness_modbus.c"),
    "uart": ("uart_async_rx.c", "harness_uart.c"),
    "cmux": ("modem_cmux.c", "modem_pipe.c", "zephyr_compat.c", "harness_cmux.c"),
}

QEMU_USER = {"arm": "qemu-arm", "riscv": "qemu-riscv64"}

SIGNAL_NUM_TO_NAME = {
    4: "SIGILL", 6: "SIGABRT", 7: "SIGBUS", 8: "SIGFPE", 11: "SIGSEGV", 5: "SIGTRAP",
}

_CRASH_NAME_RE = re.compile(r"(?:^|,)sig:(\d+)")
_CRASH_TIME_RE = re.compile(r"(?:^|,)time:(\d+)")
_SIGNAL_RE = re.compile(r"Program received signal (SIG[A-Z0-9]+)")
_FRAME_RE = re.compile(
    r"^#(\d+)\s+(?:0x[0-9a-fA-F]+\s+in\s+)?(?P<func>[^\s(]+)\s*\((?P<args>.*?)\)"
    r"(?:\s+at\s+(?P<file>[^\s:]+):(?P<line>\d+))?"
)
_PC_RE = re.compile(r"^pc\s+(0x[0-9a-fA-F]+)", re.M)
# Harness assertion macros print "[MODBUS_ASSERT] file:line: message" / "[UART_ASSERT] ..." then
# abort(); libc assert() prints "Assertion `...' failed".
_ASSERT_RE = re.compile(r"^(?:\[[A-Z]+_ASSERT\].*|.*Assertion\s.*failed.*)$", re.M)


# ----------------------------------------------------------------------------
# Pure helpers (unit-testable)
# ----------------------------------------------------------------------------

def parse_crash_name(name: str) -> Dict[str, Optional[int]]:
    """Extract signal number and time-since-start (ms) from an AFL++ crash file name."""
    m_sig = _CRASH_NAME_RE.search(name)
    m_time = _CRASH_TIME_RE.search(name)
    return {
        "sig": int(m_sig.group(1)) if m_sig else None,
        "time_ms": int(m_time.group(1)) if m_time else None,
    }


def parse_gdb_output(text: str) -> Dict[str, Any]:
    """Parse batch-mode gdb output: stop signal, backtrace frames and pc."""
    sig_m = _SIGNAL_RE.search(text)
    frames: List[Dict[str, Any]] = []
    for line in text.splitlines():
        m = _FRAME_RE.match(line.strip())
        if m:
            frames.append({
                "func": m.group("func"),
                "file": os.path.basename(m.group("file")) if m.group("file") else None,
                "line": int(m.group("line")) if m.group("line") else None,
            })
    pc_m = _PC_RE.search(text)
    exited = bool(re.search(r"exited (normally|with code)", text))
    return {
        "signal": sig_m.group(1) if sig_m else None,
        "frames": frames,
        "pc": pc_m.group(1) if pc_m else None,
        "exited": exited,
    }


def bug_key(signal: str, frames: List[Dict[str, Any]], target_files: Tuple[str, ...]) -> Dict[str, Any]:
    """Group key: signal + topmost frame that lies in the target's own source files."""
    for fr in frames:
        if fr.get("file") in target_files:
            return {
                "signal": signal,
                "function": fr["func"],
                "location": f"{fr['file']}:{fr['line']}",
                "in_target_code": True,
            }
    top = frames[0] if frames else {"func": "?", "file": None, "line": None}
    return {
        "signal": signal,
        "function": top["func"],
        "location": f"{top['file']}:{top['line']}" if top.get("file") else None,
        "in_target_code": False,
    }


def extract_assert_message(stderr_text: str) -> Optional[str]:
    m = _ASSERT_RE.search(stderr_text or "")
    return m.group(0).strip() if m else None


def classify_fault(signal: str, stderr_text: str) -> str:
    if signal == "SIGABRT":
        return "Assertion violation" if "assert" in (stderr_text or "").lower() else "Abort"
    return {
        "SIGSEGV": "Invalid memory access",
        "SIGBUS": "Bus error / misaligned access",
        "SIGFPE": "Arithmetic fault",
        "SIGILL": "Illegal instruction",
    }.get(signal, signal)


def sample_evenly(items: List[Any], limit: int) -> List[Any]:
    """Pick up to `limit` items evenly spaced, always keeping the first (earliest)."""
    if limit <= 0 or len(items) <= limit:
        return list(items)
    step = (len(items) - 1) / float(limit - 1) if limit > 1 else 0
    idx = sorted({int(round(i * step)) for i in range(limit)} | {0})
    return [items[i] for i in idx]


# ----------------------------------------------------------------------------
# Replay
# ----------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def replay_one(qemu: str, gdb: str, binary: str, crash_path: str, timeout: int) -> Dict[str, Any]:
    port = _free_port()
    qp = subprocess.Popen(
        [qemu, "-g", str(port), binary, crash_path],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    gdb_cmd = [
        gdb, "-batch", "-nx", "-q", "-ex", "set pagination off", "-ex", "set confirm off",
        "-ex", f"target remote 127.0.0.1:{port}", "-ex", "continue",
        "-ex", "bt 20", "-ex", "info registers pc", binary,
    ]
    gdb_out = ""
    err = None
    try:
        gp = subprocess.run(gdb_cmd, capture_output=True, text=True, timeout=timeout)
        gdb_out = (gp.stdout or "") + "\n" + (gp.stderr or "")
    except subprocess.TimeoutExpired:
        err = "gdb_timeout"
    finally:
        try:
            qp.kill()
        except OSError:
            pass
        try:
            _, qerr = qp.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            qerr = ""
    parsed = parse_gdb_output(gdb_out)
    parsed["qemu_stderr"] = qerr or ""
    parsed["error"] = err
    parsed["gdb_excerpt"] = gdb_out[-600:]
    return parsed


def find_crash_dir(out_dir: str) -> Optional[str]:
    for rel in (os.path.join("default", "crashes"), "crashes"):
        p = os.path.join(out_dir, rel)
        if os.path.isdir(p):
            return p
    return None


def list_crashes(crash_dir: str) -> List[Dict[str, Any]]:
    rows = []
    for fn in os.listdir(crash_dir):
        full = os.path.join(crash_dir, fn)
        if fn.startswith(".") or fn == "README.txt" or not os.path.isfile(full):
            continue
        meta = parse_crash_name(fn)
        rows.append({"name": fn, "path": full, **meta})
    rows.sort(key=lambda r: (r["time_ms"] if r["time_ms"] is not None else 1 << 60, r["name"]))
    return rows


def triage(out_dir: str, binary: str, arch: str, target: str, max_crashes: int, timeout: int) -> Dict[str, Any]:
    crash_dir = find_crash_dir(out_dir)
    crashes = list_crashes(crash_dir) if crash_dir else []
    first_crash_ms = next((c["time_ms"] for c in crashes if c["time_ms"] is not None), None)

    raw_by_signal: Dict[str, int] = {}
    for c in crashes:
        name = SIGNAL_NUM_TO_NAME.get(c["sig"], f"SIG{c['sig']}") if c["sig"] is not None else "UNKNOWN"
        raw_by_signal[name] = raw_by_signal.get(name, 0) + 1

    qemu = shutil.which(QEMU_USER.get(arch, ""))
    gdb = shutil.which("gdb-multiarch")
    result: Dict[str, Any] = {
        "arch": arch,
        "target": target,
        "binary": binary,
        "crashes_total": len(crashes),
        "raw_by_signal": raw_by_signal,
        "first_crash_time_ms": first_crash_ms,
    }

    if not crashes:
        result.update({"method": "gdb_qemu_user" if (qemu and gdb) else "signal_only",
                       "crashes_replayed": 0, "reproduced": 0, "unreproduced": 0,
                       "replay_errors": 0, "distinct_bugs": 0, "bugs": [],
                       "first_reproduced_time_ms": None})
        return result

    if not (qemu and gdb and os.path.isfile(binary)):
        # Coarse fallback: one "bug" per signal number.
        bugs = [{"id": i + 1, "signal": sig, "fault_type": classify_fault(sig, ""),
                 "function": None, "location": None, "count": n, "first_seen_ms": None,
                 "example": None}
                for i, (sig, n) in enumerate(sorted(raw_by_signal.items()))]
        result.update({"method": "signal_only", "crashes_replayed": 0, "reproduced": 0,
                       "unreproduced": 0, "replay_errors": 0, "distinct_bugs": len(bugs),
                       "bugs": bugs, "first_reproduced_time_ms": None,
                       "note": "qemu-user/gdb-multiarch/binary unavailable; grouped by signal only"})
        return result

    target_files = TARGET_SOURCES.get(target, ())
    chosen = sample_evenly(crashes, max_crashes)
    groups: Dict[Tuple[str, str, Optional[str]], Dict[str, Any]] = {}
    reproduced = unreproduced = errors = 0
    first_repro_ms: Optional[int] = None
    unrepro_examples: List[str] = []

    for c in chosen:
        r = replay_one(qemu, gdb, binary, c["path"], timeout)
        if r["error"] or (r["signal"] is None and not r["exited"]):
            errors += 1
            continue
        if r["signal"] is None:
            unreproduced += 1
            if len(unrepro_examples) < 10:
                unrepro_examples.append(c["name"])
            continue
        reproduced += 1
        key = bug_key(r["signal"], r["frames"], target_files)
        gk = (key["signal"], key["function"], key["location"])
        g = groups.get(gk)
        if g is None:
            g = {**key, "fault_type": classify_fault(key["signal"], r["qemu_stderr"]),
                 "message": extract_assert_message(r["qemu_stderr"]),
                 "count": 0, "first_seen_ms": None, "example": c["name"],
                 "pc": r["pc"], "backtrace": [f"{f['func']} ({f['file']}:{f['line']})" if f["file"] else f["func"]
                                              for f in r["frames"][:8]]}
            groups[gk] = g
        g["count"] += 1
        if c["time_ms"] is not None and (g["first_seen_ms"] is None or c["time_ms"] < g["first_seen_ms"]):
            g["first_seen_ms"] = c["time_ms"]
        if c["time_ms"] is not None and (first_repro_ms is None or c["time_ms"] < first_repro_ms):
            first_repro_ms = c["time_ms"]

    bugs = sorted(groups.values(), key=lambda g: (g["first_seen_ms"] is None, g["first_seen_ms"] or 0))
    for i, b in enumerate(bugs, 1):
        b["id"] = i
    result.update({
        "method": "gdb_qemu_user",
        "crashes_replayed": len(chosen),
        "sampled": len(chosen) < len(crashes),
        "reproduced": reproduced,
        "unreproduced": unreproduced,
        "unreproduced_examples": unrepro_examples,
        "replay_errors": errors,
        "distinct_bugs": len(bugs),
        "first_reproduced_time_ms": first_repro_ms,
        "bugs": bugs,
    })
    return result


def _infer_target(binary: str, manifest_target: str) -> str:
    if manifest_target:
        return manifest_target
    base = os.path.basename(binary)
    for t in TARGET_SOURCES:
        if t in base:
            return t
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Replay crashes under qemu-user + GDB and group into distinct bugs.")
    ap.add_argument("--out-dir", required=True, help="Campaign output directory")
    ap.add_argument("--binary", required=True, help="Cross-compiled target binary (with debug info)")
    ap.add_argument("--arch", required=True, choices=sorted(QEMU_USER))
    ap.add_argument("--target", default="", help="modbus|uart|cmux (default: from manifest.json / binary name)")
    ap.add_argument("--max-crashes", type=int, default=150, help="Replay at most N crashes (evenly sampled, earliest kept)")
    ap.add_argument("--timeout", type=int, default=30, help="Per-crash gdb timeout in seconds")
    ap.add_argument("--output", default="", help="Output JSON (default: <out-dir>/evaluation/crash_triage.json)")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out_dir)
    manifest_target = ""
    mp = os.path.join(out_dir, "manifest.json")
    if os.path.isfile(mp):
        with open(mp, "r", encoding="utf-8") as f:
            manifest_target = str(json.load(f).get("target", ""))
    target = _infer_target(args.binary, args.target or manifest_target)

    t0 = time.time()
    result = triage(out_dir, os.path.abspath(args.binary), args.arch, target, args.max_crashes, args.timeout)
    result["triage_seconds"] = round(time.time() - t0, 1)

    out_path = args.output or os.path.join(out_dir, "evaluation", "crash_triage.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[triage] {os.path.basename(out_dir)} method={result['method']} crashes={result['crashes_total']} "
          f"replayed={result.get('crashes_replayed')} reproduced={result.get('reproduced')} "
          f"distinct_bugs={result['distinct_bugs']} -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

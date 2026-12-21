"""Opt-in instruction timing against interp816's counted-bus model.

Fetch bytes are charged without reading the ROM twice. Architectural data
accesses use the runtime paced helpers; remaining CPU cycles are internal/6.
Unsupported instructions tier to the interpreter before any charge. In
particular, indirect pointers/dispatches are not re-read to estimate timing.
This is instruction-boundary clock parity, not a bus-phase scheduler.

plan_block() extends the same recipe to whole multi-instruction basic
blocks of ordinary (non-region-paced) AOT functions: the interpreter
charges master = Σ region_speed(bus access) + (cyc − bus accesses) × 6
(interp_bridge.c), with every runtime modifier (D.l, page-cross,
branch-taken) an internal +6 cycle (interp816.c idle cycles). The block
keeps its exact static bus charge; the flat code-rate master charge is
replaced by a fetch+internal precharge plus per-access paced helpers.
Blocks with any unsupported instruction keep the flat charge (conservative
fallback), so coverage only grows where the recipe is verified against
the emitted code.
"""
import re

import snes65816 as d

_M = {"LDA", "STA", "ORA", "AND", "EOR", "ADC", "SBC", "CMP", "BIT", "STZ"}
_X = {"LDX", "LDY", "STX", "STY", "CPX", "CPY"}
_RMW = {"ASL", "LSR", "ROL", "ROR", "INC", "DEC", "TSB", "TRB"}
_DIRECT = {d.DP, d.DP_X, d.DP_Y, d.ABS, d.ABS_X, d.ABS_Y, d.LONG, d.LONG_X, d.STK}
_SPECIAL = {"COP", "BRK", "WAI", "STP", "PEI", "XCE"}
_BUS_CALL = re.compile(r"\bcpu_(?:read|write)(8|16)\(")


def data_bytes(insn):
    """Known architectural data bytes, or None for conservative fallback."""
    name, mode = insn.mnem, insn.mode
    if name == "RTI":
        # Native-mode RTI pulls P, PC and PB (4 stack bytes); the emitter
        # assumes native mode (e=0) throughout, matching the e_add model.
        return 4
    if name in ("MVN", "MVP"):
        # Block move: the emitted loop's read+write pair (2 bytes); the
        # opcode/operand fetches are precharged per byte and the per-repeat
        # charge is handled specially in plan_block.
        return 2
    if name in _SPECIAL or getattr(insn, "dispatch_entries", None):
        return None
    if name in {"JSR", "JMP"} and mode not in {d.ABS, d.LONG}:
        return None
    m = 1 if insn.m_flag else 2
    x = 1 if insn.x_flag else 2
    if name in {"PHA", "PLA"}: return m
    if name in {"PHX", "PLX", "PHY", "PLY"}: return x
    if name in {"PHP", "PLP", "PHB", "PLB", "PHK"}: return 1
    if name in {"PHD", "PLD", "PEA", "PER", "JSR", "RTS"}: return 2
    if name in {"JSL", "RTL"}: return 3
    if mode in {d.IMP, d.ACC, d.IMM, d.REL, d.REL16}:
        return 0
    if name == "JMP" and mode in {d.ABS, d.LONG}:
        return 0
    if mode not in _DIRECT:
        return None
    if name in _M: return m
    if name in _X: return x
    if name in _RMW: return m * 2
    return None


def plan(insn, lines, cpu_cycles, *, live_operand=False):
    """Return fetch/internal precharge and paced body, or None.

    Checking the emitted byte-access count prevents an optimization or new
    lowering from silently invalidating a previously supported bus recipe.
    The supported bodies have one straight-line data-access sequence; complex
    dispatch/pointer/control helpers deliberately remain authoritative LLE.
    """
    from v2.region_pointers import MODES, plan as pointer_plan
    if insn.mode in MODES and not live_operand:
        return pointer_plan(insn, lines, cpu_cycles)
    count = data_bytes(insn)
    if count is None or live_operand:
        return None
    text = "\n".join(lines)
    actual = sum(int(bits) // 8 for bits in _BUS_CALL.findall(text))
    internal = cpu_cycles - insn.length - count
    if actual != count or internal < 0:
        return None
    # Opcode/operand fetch wraps within the live program bank. Do not call a
    # read accessor: materialized immediate bytes already supplied their value.
    pc = insn.addr & 0xFFFF
    costs = [f"cpu_region_speed(((uint32)cpu->PB << 16) | 0x{(pc + n) & 0xFFFF:04X}u)"
             for n in range(insn.length)]
    if internal:
        costs.append(str(internal * 6))
    paced = re.sub(r"\bcpu_(read|write)(8|16)\(", r"cpu_\1\2_paced(", text)
    # Dynamic DP/page/branch additions are native instruction time too. Credit
    # at its origin, never infer elapsed time around nested mixed-tier calls.
    paced = re.sub(r"cpu->master_cycles\s*\+=\s*([^;]+);",
                   r"cpu_add_aot_master_cycles(cpu, \1);", paced).split("\n")
    return " + ".join(costs), paced, []


def _pointer_bus_bytes(insn):
    """Data bus bytes of a supported pointer-mode instruction, else None.

    Same conservative mnemonic set as the instruction-paced recipe
    (region_pointers.NAMES): the architectural pointer fetch (2 bytes, 3 for
    the long [dp] modes) plus the data width. plan_block's emitted-line
    bus-count check then refuses lowerings that fetch the pointer more than
    once (the current [dp],Y lowering duplicates the fetch expression in the
    bank and address arguments) or split word accesses, so only exactly
    modeled shapes are paced.
    """
    from v2.region_pointers import NAMES
    if insn.mnem not in NAMES:
        return None
    pointer = 3 if insn.mode in {d.INDIR_L, d.INDIR_LY} else 2
    width = 1 if insn.m_flag else 2
    return pointer + width


 # ── Whole-block pacing for ordinary AOT functions ────────────────────────
#
# Coverage counters (regen-time visibility; read via pace_stats_report()).
_PACE_STATS = {"paced_blocks": 0, "fallback_blocks": 0, "reasons": {}}


def _pace_stat(reason):
    if reason is None:
        _PACE_STATS["paced_blocks"] += 1
    else:
        _PACE_STATS["fallback_blocks"] += 1
        r = _PACE_STATS["reasons"]
        r[reason] = r.get(reason, 0) + 1


def pace_stats_report():
    """One-line summary of plan_block coverage (cumulative this process)."""
    reasons = ", ".join(f"{k}={v}" for k, v in sorted(
        _PACE_STATS["reasons"].items(), key=lambda kv: -kv[1]))
    return (f"pace-stats paced_blocks={_PACE_STATS['paced_blocks']} "
            f"fallback_blocks={_PACE_STATS['fallback_blocks']} {reasons}")


def plan_block(entries, block_cyc_const):
    """Pace a whole basic block against the interpreter's master model.

    `entries` is one (insn, lines, cyc_const, live_operand, skipped) tuple
    per instruction of the block, in emission order; `lines` are exactly
    the emitted C lines of that instruction (dynamics included).
    Returns (precharge_expr, paced_lines) or None when any instruction is
    unsupported — the caller then keeps the flat code-rate master charge
    for the whole block (all-or-nothing, conservative).

    Master model matched (interp_bridge.c: master = Σ region_speed per bus
    access + (cyc − bus accesses) × 6):
      - fetch bytes: cpu_region_speed(live PB : pc+n) per byte, precharged;
      - data/stack bytes: paced accessors charge region_speed at the access
        with the live address (S/D/DB evolution inside the block included);
      - internal cycles: static (cyc − fetch − data) × 6, precharged;
      - runtime modifiers (D.l / page-cross / branch-taken): the interpreter
        counts each as an internal cycle (interp816.c idle), so their master
        charge becomes a flat 6; their bus +1 charges stay untouched;
      - pointer modes ((dp), (dp,X), (dp),Y, [dp], [dp],Y, (d,S),Y) for the
        region_pointers mnemonic set: the pointer fetch and the data access
        are both rewritten to the paced accessors (charged at the live
        address), with bus bytes = pointer fetch + data width. Lowerings
        that fetch the pointer more than once or split word accesses fail
        the bus-count check and keep the flat charge.
    """
    from v2.region_pointers import MODES as _POINTER_MODES
    precharges = []
    paced_all = []
    total = 0
    for insn, lines, cyc, live, skipped in entries:
        if skipped:
            _pace_stat("skipped-insn")
            return None
        if live or getattr(insn, "dispatch_entries", None):
            _pace_stat("live-or-dispatch")
            return None
        if getattr(insn, "mode", None) in _POINTER_MODES:
            count = _pointer_bus_bytes(insn)
            if count is None:
                _pace_stat("pointer-mode-unsupported")
                return None
        else:
            count = data_bytes(insn)
            if count is None:
                _pace_stat("unsupported-insn")
                return None
        if cyc is None:
            _pace_stat("no-cycle-const")
            return None
        total += cyc
        internal = cyc - insn.length - count
        if internal < 0:
            _pace_stat("negative-internal")
            return None
        text = "\n".join(lines)
        actual = sum(int(bits) // 8 for bits in _BUS_CALL.findall(text))
        # Width-2 indexed-indirect accesses emit a bank-carry conditional:
        # both branches appear as static call sites (read8+read8 plus
        # read16/write16 = runtime + 2 bytes) while exactly one branch
        # executes, so the runtime byte count still equals `count`.
        carry = text.count("== 0xffff")
        if actual != count and actual != count + 2 * carry:
            _pace_stat("bus-count-mismatch")
            return None
        pc = insn.addr & 0xFFFF
        for n in range(insn.length):
            precharges.append(
                f"cpu_region_speed(((uint32)cpu->PB << 16) | 0x{(pc + n) & 0xFFFF:04X}u)")
        if internal:
            precharges.append(str(internal * 6))
        paced = re.sub(r"\bcpu_(read|write)(8|16)\(", r"cpu_\1\2_paced(", text)
        if insn.mnem in ("MVN", "MVP"):
            # Block moves re-execute per byte in the interpreter, re-fetching
            # the 3 opcode/operand bytes each time. The emitted loop transfers
            # the byte with (now paced) read/write helpers that charge
            # themselves, so the per-repeat charge covers only the next
            # byte's fetches and internal cycles; the block precharge above
            # covered the first byte's.
            fetch = " + ".join(
                f"cpu_region_speed(((uint32)cpu->PB << 16) | 0x{(pc + n) & 0xFFFF:04X}u)"
                for n in range(insn.length))
            paced = re.sub(r"cpu->master_cycles \+= 7 \* [^;]+;",
                           f"cpu_add_aot_master_cycles(cpu, {fetch} + {internal * 6});",
                           paced)
        # Runtime modifiers are internal cycles in the interpreter (+6 master
        # each), not bus accesses at the code-region rate.
        paced = re.sub(r"cpu->master_cycles\s*\+=\s*[^;]+;",
                       "cpu_add_aot_master_cycles(cpu, 6);", paced)
        paced_all.extend(paced.split("\n"))
    if total != block_cyc_const:
        _pace_stat("cycle-sum-mismatch")
        return None
    _pace_stat(None)
    return " + ".join(precharges), paced_all


def mmio_guard(insn):
    """Pure address predicates only; never perform a data/pointer read."""
    count = data_bytes(insn)
    if not count:
        return None
    mode, name, value = insn.mode, insn.mnem, insn.operand
    stack = {"PHA", "PLA", "PHX", "PLX", "PHY", "PLY", "PHP", "PLP", "PHB", "PLB",
             "PHK", "PHD", "PLD", "PEA", "PER", "JSR", "JSL", "RTS", "RTL"}
    if name in stack:
        # Conservative window also covers every preincrement/decrement byte.
        return "cpu->S >= 0x1FFBu && cpu->S < 0x6005u"
    idx = " + cpu->X" if mode in {d.DP_X, d.ABS_X, d.LONG_X} else " + cpu->Y" if mode in {d.DP_Y, d.ABS_Y} else ""
    if mode in {d.DP, d.DP_X, d.DP_Y}:
        ea = f"(uint16)(cpu->D + 0x{value & 0xFF:02X}u{idx})"
    elif mode == d.STK:
        ea = f"(uint16)(cpu->S + 0x{value & 0xFF:02X}u)"
    elif mode in {d.ABS, d.ABS_X, d.ABS_Y}:
        ea = f"((((uint32)cpu->DB << 16) + 0x{value & 0xFFFF:04X}u{idx}) & 0xFFFFFFu)"
    elif mode in {d.LONG, d.LONG_X}:
        ea = f"((0x{value & 0xFFFFFF:06X}u{idx}) & 0xFFFFFFu)"
    else:
        return None
    # RMW count includes both directions, but maximum accessed width is half.
    width = count // 2 if name in _RMW else count
    terms = [f"(({ea}) & 0xFFFFu) == 0xFFFFu"] if width > 1 else []
    for n in range(width):
        adr = f"(({ea}) + {n}u)"
        terms.append(f"((({adr} >> 16) & 0x7Fu) < 0x40u && ({adr} & 0xFFFFu) >= 0x2000u && ({adr} & 0xFFFFu) < 0x6000u)")
    return " || ".join(terms)

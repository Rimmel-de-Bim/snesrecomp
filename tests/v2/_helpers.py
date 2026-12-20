"""Shared helpers for v2 decoder/cfg/ir tests."""
import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parent.parent.parent
if str(REPO / 'recompiler') not in sys.path:
    sys.path.insert(0, str(REPO / 'recompiler'))


def make_lorom_bank0(blobs: dict) -> bytes:
    """Build a 32KB LoROM bank-0 image. `blobs` maps local PC ($8000+)
    to the bytes that should appear there. Padding is zero."""
    rom = bytearray(0x8000)
    for pc, blob in blobs.items():
        assert 0x8000 <= pc <= 0xFFFF, f"PC ${pc:04X} out of LoROM bank-0 range"
        off = pc - 0x8000
        end = off + len(blob)
        assert end <= 0x8000, f"blob at ${pc:04X} overruns bank end"
        rom[off:end] = blob
    return bytes(rom)


def c_function(source: str, name: str) -> str:
    """Extract one top-level C function definition by name (brace matching)."""
    import re
    start = re.search(r"(?m)^(?:static\s+)?(?:inline\s+)?[A-Za-z_]\w*\s+\**"
                      + re.escape(name) + r"\(", source).start()
    brace = source.index("{", start)
    depth = 1
    end = brace + 1
    while depth:
        depth += (source[end] == "{") - (source[end] == "}")
        end += 1
    return source[start:end] + "\n"


def paced_runtime_snippet(repo) -> str:
    """C snippet providing the region-paced runtime symbols that whole-block
    paced emission references (cpu_region_speed, cpu_add_aot_master_cycles,
    the paced accessors), extracted from the real runner sources, plus the
    minimal Snes fixture they reference. Append after a seam._HARNESS-based
    support block, before the generated code. The harness must still define
    `int snes_frame_counter;` (referenced by the paced accessors' PACELOG
    block) and must not define `struct Snes` itself."""
    runtime = (repo / "runner/src/cpu_state.c").read_text(encoding="utf-8")
    snes_h = (repo / "runner/src/snes/snes.h").read_text(encoding="utf-8")
    snippet = (
        "typedef struct { int portTimeValid; } FakeApu;\n"
        "struct Snes { void *cart; FakeApu *apu; bool cpuReadClocked; };\n"
        "Snes *g_snes;\n"
        "static inline bool snes_set_cpu_read_clocked(Snes *snes, bool clocked);\n"
    )
    snippet += c_function(snes_h, "snes_set_cpu_read_clocked")
    snippet += c_function(runtime, "is_hw_reg")
    snippet += "void (*g_cpu_aot_master_credit_hook)(CpuState *cpu, uint64 clocks);\n"
    snippet += "void (*g_cpu_aot_instruction_boundary_hook)(CpuState *cpu);\n"
    snippet += "\n".join(c_function(runtime, n) for n in (
        "cpu_aot_instruction_boundary", "cpu_add_aot_master_cycles",
        "cpu_region_speed", "cpu_read8_paced", "cpu_read16_paced",
        "cpu_write8_paced", "cpu_write16_paced"))
    return snippet

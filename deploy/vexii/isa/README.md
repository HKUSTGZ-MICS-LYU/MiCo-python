# Vexii RV32 ISA check (optional)

Run the **original, unstripped** MiCo `TARGET=vexii LARGE_RAM=1 OPT=simd
MARCH=rv32imafc_zifencei` ELF. This is a single-hart functional test, not RTL
or a cycle-accurate model. It does not patch the ELF, inject arguments, initialize
`gp`, or replace inference with host code. Only run trusted project ELFs.

## Dependencies

* Linux, Bash, GNU coreutils (including `timeout`), `flock` from util-linux, and
  a C++17 compiler (`CXX`, default `g++`; tested with GCC 11.4).
* A **matching installed Spike library and headers**, not just the `spike` CLI:
  `include/riscv/processor.h`, `include/fesvr/elfloader.h` and `lib/libriscv.so`.
  Tested with Chipyard's Spike 1.1.1-dev, headers matching riscv-isa-sim revision
  `76858cc3aa178446584eae52f82e0a933e71f8db`. Spike's C++ interfaces change
  between revisions. Use the same build for the headers and library. The runner
  also searches the sibling Conda `../lib` for Chipyard's newer `libstdc++`.
* Only for building target ELFs and running the checks: GNU make, the MiCo-Lib
  checkout, and `riscv64-unknown-elf-{gcc,objdump,objcopy}` on `PATH` with
  `rv32imafc/ilp32f` multilib and newlib (tested with GCC 15.1.0).

## Run

From the MiCo repository root, set `RUNNER` to this directory and choose one
Spike discovery method: `SPIKE_PREFIX` (highest priority), `CHIPYARD_DIR` as
shown below, or an installed `spike` on `PATH` under `<prefix>/bin`.

```bash
RUNNER=deploy/vexii/isa
export CHIPYARD_DIR=/path/to/chipyard
# Equivalent: export SPIKE_PREFIX="$CHIPYARD_DIR/.conda-env/riscv-tools"
export ISA_BUILD="$PWD/output/cactus-isa"
"$RUNNER/run.sh" /absolute/path/to/model.elf
```

`run.sh` builds and caches the host executable on demand in `ISA_BUILD`
(default: `output/cactus-isa/` below the current directory); it does not rebuild the target.
It compiles `rv32.cc` with `-std=c++17 -O3`, the prefix's `include` and
`lib` directories, matching runtime search paths and `-lriscv`. A missing or
incompatible Spike installation is an error, not a fallback to another model.

Guest output goes to stdout; diagnostic messages, terminal PC, `a0`, trap
CSRs and speed go to stderr. To capture them separately with explicit limits:

```bash
mkdir -p "$ISA_BUILD"
TIMEOUT_SEC=600 MAX_INSNS=100000000000 "$RUNNER/run.sh" /path/to/model.elf \
    >"$ISA_BUILD/model.out" 2>"$ISA_BUILD/model.isa.log"
```

Both limits are positive decimal integers; the example shows the defaults.
The wall deadline covers the host executable, not its first compilation.

| Status | Meaning |
| --- | --- |
| 0 | Reached `pass` with `a0 == 0`. |
| 1 | Reached `fail`, or returned nonzero from `main` into `pass/mainDone`. |
| 2 | Trap (includes `mcause`, `mepc`, `mtval`), halt, bad input/configuration or build error. |
| 124 | Instruction budget (`[isa] LIMIT`) or wall timeout (`timeout:`). |

Other nonzero host/tool errors are also failures. `pass` alone is insufficient:
the target's `start.S` branches to `pass` even if `main` returns an error.
`exit(n)` selects one of the two self-loops. Retain the ELF symbol table;
stripped files are rejected, not matched by guessing addresses.

## Reproduce the tests

With the above environment, the following command builds fresh, isolated
target files in `$ISA_BUILD/verify.XXXXXX` without invoking `make clean`:

```bash
"$RUNNER/check.sh" "$PWD"
```

It checks signed Q8 dot products including a scalar tail and `-128` extrema,
RVF, character/hex/time MMIO, exact executed `v4s8` count, unsupported custom
opcode, explicit failure, nonzero `main`, out-of-RAM store, stripped symbols,
instruction cap and wall timeout. To build just the positive test manually
in a **fresh** output directory (no spaces in Makefile paths):

```bash
mkdir -p output/cactus-isa/manual
cp "$RUNNER/smoke.c" output/cactus-isa/manual/
TMPDIR="$PWD/output/cactus-isa/manual" make -C project -j4 \
    MAIN=../output/cactus-isa/manual/smoke BUILD=../output/cactus-isa/manual/objects \
    TARGET=vexii LARGE_RAM=1 OPT=simd MARCH=rv32imafc_zifencei compile
"$RUNNER/run.sh" "$PWD/output/cactus-isa/manual/smoke.elf"
```

Expected: `dot=-32480 bound=65536 scaled=-8120`, `00010000`, a positive
`ticks` value, `smoke OK`, `[isa] PASS` and `v4s8=8388610` (two boundary
checks plus 131072 calls of 64 dots). One local run retired 67,241,984
instructions in 0.217599 s (~309 MIPS). This is a tight-loop host throughput
example, **not** model throughput, end-to-end time, or Vexii performance.

## Scope

Spike loads `PT_LOAD` segments into 64 MiB at `0x80000000..0x83ffffff` and
starts at the ELF entry in M mode. It executes RV32IMAFC with Zicsr, Zifencei
and Zicntr. Only `.insn r 0x0b, 4, 1` is added: `rd` receives four signed
byte products summed to int32, without accumulation into old `rd`. Other
custom opcodes, unhandled accesses and misaligned loads/stores trap.

MMIO: `0x10000000` emits a character, `0x10000008` emits a hexadecimal word,
and `0x1001bff8/0x1001bffc` report the low/high simulated instruction clock.
Spike updates counters in batches of at most 1024 instructions. Terminal
polling can include up to 1023 final self-loop instructions in `instret`.
The harness assumes the MiCo bare-metal runtime with no trap handler, no WFI
wakeup, and no host-provided `argc/argv`. Compare model outputs to an independent
reference separately; a successful exit is not an accuracy check.

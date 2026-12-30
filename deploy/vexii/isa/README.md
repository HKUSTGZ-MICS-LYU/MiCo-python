# Vexii RV32 ISA check (optional)

Run the **original, unstripped** MiCo `TARGET=vexii LARGE_RAM=1 OPT=simd
MARCH=rv32imafc_zifencei` ELF (default) or a `vexii_soc` VPU CFU ELF
(explicit `CFU_VLEN` below). This is a single-hart functional test, not RTL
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
the non-SoC `start.S` branches to `pass` even if `main` returns an error.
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

## Optional MiCoSoc VPU CFU mode

For SoC firmware built with `TARGET=vexii_soc OPT=cfu VLEN=128 SPRAM=1
RAM_SIZE=256K SPARSE_RAM_SIZE=64M STACK_SIZE=512K HEAP_SIZE=0
MARCH=rv32imafc_zifencei` and `-DUSE_GP`, opt in **per command**. Leave both
CFU variables unset for the default scalar SIMD tests. `CFU_VLEN` accepts 128,
256 or 512 **bits**, matching `VLEN` at build time. `CFU_VREGS` accepts 2
(default) or 4 and requires `CFU_VLEN`. Use 4 with `VPU_SCHEDULE=2` for the
alternating key registers. The instructions do not encode the VPU length.
An ELF `__mico_cfu_vlen` must match exactly; `__mico_cfu_vregs` must specify
a supported **minimum** no greater than the selected register count. For older
objects without these symbols, verify build settings separately. Changing the
modelled vector length does not bypass any firmware-specific build constraints.

```bash
CFU_VLEN=128 "$RUNNER/check.sh" "$PWD"
CFU_VLEN=512 CFU_VREGS=4 "$RUNNER/check.sh" "$PWD"
# Example: 128-bit firmware with VPU_SCHEDULE=2 and CACTUS_QK_BATCH=1
CFU_VLEN=128 CFU_VREGS=4 MAX_INSNS=500000000000 TIMEOUT_SEC=5400 \
    "$RUNNER/run.sh" /absolute/path/to/soc-cfu.elf \
    >"$ISA_BUILD/soc.out" 2>"$ISA_BUILD/soc.isa.log"
```

This selects two disjoint RAM banks: 256 KiB at `0x80000000` and 64 MiB
at `0x82000000`. The SoC UART accepts 32-bit writes at `0x10001000`; its
status at `0x10001004` reports one TX slot. The simulated CLINT clock is the
same as below. Scalar SIMD and its debug console are **not** available.

The implemented Q8×Q8 instructions serve both `MiCo_Q8_MatMul` and
`MiCo_Q8_MatVecStrided` (not BitNet CFU):
enable with CSR `0xbc0` bit 31, custom-0 `funct7=0`, CONFIG (funct3 2,
raw rs1/rs2 fields 8/8), LOAD (4, XPR address in rs1, bank index in rs2)
and VDOT (1, raw bank IDs in rs1/rs2, signed sum of `CFU_VLEN / 8` byte
products in rd). Registers 2 and 3 require explicit `CFU_VREGS=4`. Each LOAD
snapshots `CFU_VLEN / 64` aligned little-endian 8-byte beats in program order. The runner
rejects disabled operations, VDOT before CONFIG or without initialized
operands, unsupported widths, invalid banks and inaccessible beats. These
checks guard the software contract; they are not claims about hardware
exception behavior. Spike does not model TileLink delays, cache coherence,
UART timing, contention, early LOAD acknowledgement, scoreboard stalls or
beat-level chaining. Use RTL to check these and to measure cycles.

Check `cfu_config`, `cfu_load` and `cfu_vdot` on stderr against the expected
workload in addition to output parity and exit status. At VLEN=128 the original
per-key 48-byte Q·K needs 1 CONFIG, 6 LOADs and 3 VDOTs; `v4s8` must be zero.
For a short aligned batch of N such keys reusing one query slice per pass,
expect 1 CONFIG, `3*(N+1)` LOADs and `3*N` VDOTs. Register-blocked tiles,
window splits and masked keys can change the number of calls or query LOADs.

The opt-in self-test links `OPT='cfu ref'` with `VPU_SCHEDULE=0` (2 registers)
or `VPU_SCHEDULE=2` (4 registers). It compares across the two RAM banks,
including a scalar tail and the all-`-128` bound (`-44544` and `262144` at
128 bits); it expects 2 CONFIGs, 8 LOADs, 4 VDOTs. The odd three-row strided
test expects 1 CONFIG, 4 LOADs, 3 VDOTs and matches the scalar reference. A
raw register 2/3 test exercises the final byte of each vector. Negative cases
check mode and symbol mismatches, disabled/uninitialized use, unsupported
precision, invalid banks, the memory hole, upper bound, misalignment and a
vector crossing the RAM limit. To exercise the full supported matrix:

```bash
for bits in 128 256 512; do
    for regs in 2 4; do
        CFU_VLEN=$bits CFU_VREGS=$regs "$RUNNER/check.sh" "$PWD"
    done
done
```

## Default scalar SIMD mode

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

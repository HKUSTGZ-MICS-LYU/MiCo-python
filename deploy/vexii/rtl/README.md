# MiCo on VexiiRiscv RTL

By default `run.sh` runs a bare-metal ELF on Verilator using the hardware project's
`ParamMiCo`, `MiCoMultiCyclePlugin` (32-bit SIMD) and `TestOptions`. It is not
Spike or the BitNet CFU. The core is RV32IMAFC with Zicsr, Zifencei, counters,
I/D L1 and BTB. Main RAM is `0x80000000..0x83ffffff` (64 MiB); the simulator
console is at `0x10000000`. RVLS checking is disabled for the custom ISA.

## Dependencies

Linux, Bash, `flock`, GNU make, C++, Verilator, a JDK with JNI headers, and
an **already built** compatible VexiiMico checkout. Use the pinned `hw/VexiiMico`
submodule (VPU changes on `mico_soc` at `affee71`). The earlier experimental
branch is not required. The integration check rebuilt the Vexii sources with
JDK 11, Scala 2.12.18, the pinned RVLS bindings and cached SpinalHDL dev classes
reporting `72624decebcfb88543ec7f4dfb292cccd946669a`, then used Verilator
5.035 devel. A fresh SpinalHDL build may differ. The historical hardware
gitlink `d2c429b3` does **not** provide `ParamMiCo`.

The current MiCo-Lib SoC linker reserves a Coral VRAM header. For these non-RVV
profiles it must be an empty, zero-address, zero-flags placeholder after the two
real LOAD segments. The host and RTL checks also accept the original two-bank ELF.

To prepare dependencies in a **writable** hardware checkout, initialize its
SpinalHDL and RVLS sources and use its sbt build. Skip this step if built:

```bash
export VEXII_DIR=/path/to/VexiiMico
export JAVA_HOME=/path/to/jdk
export PATH="$JAVA_HOME/bin:$PATH"
(cd "$VEXII_DIR" && git submodule update --init --recursive ext/SpinalHDL ext/rvls &&
  sbt compile 'export Runtime / fullClasspath')
```

The launcher only reads `VEXII_DIR/target/streams/runtime/fullClasspath/_global/streams/export`
and the classes/JARs it references. Alternatively, set `VEXII_CLASSPATH` to a
colon-separated list of absolute paths including Scala compiler, IDSL plugin JAR,
SpinalHDL, RVLS bindings and VexiiMico classes. No third-party source, build
artifacts or caches are bundled here. Use a new `RTL_WORK` after rebuilding
hardware in place. Runs sharing a work directory are serialized by `flock`.

## Run

From the MiCo-python root, set `DRIVER` to this directory. Use an isolated
writable work directory without spaces outside the hardware checkout:

```bash
DRIVER=deploy/vexii/rtl
export RTL_WORK="$PWD/output/vexii-rtl"
bash "$DRIVER/run.sh" /absolute/path/to/model.elf
```

For a standalone smoke test, use a `riscv64-unknown-elf-gcc` toolchain with
RV32 `ilp32f` multilib (tested: GCC 15.1). The build stays outside `project/`:

```bash
mkdir -p "$RTL_WORK/smoke"
cp "$DRIVER/smoke.c" "$RTL_WORK/smoke/"
make -j4 -C "$RTL_WORK/smoke" -f "$PWD/project/Makefile" \
  MICO_DIR="$PWD/project/MiCo-Lib" MAIN=smoke BUILD=objects TARGET=vexii \
  OPT=simd MARCH=rv32imafc_zifencei LARGE_RAM=1 EXTRA_CFLAGS=-DUSE_GP compile
bash "$DRIVER/run.sh" "$RTL_WORK/smoke/smoke.elf"
```

Expect `MICO dot8x8=74 dot8x4=74 scaled=37`,
`MICO_COMMITS=4 DOTP8x8=2 DOTP8x4=2`, then `CACTUS_RTL_PASS`.
`MICO_COMMITS` counts actual MiCo instructions at the RTL commit port, not
opcodes present in the binary. The IPC row covers startup and console I/O too.

Target ELFs must be little-endian RV32, single-float ABI, entry `0x80000000`,
with in-place load segments and unstripped `pass` and `fail` symbols. The 64 MiB
linker template reserves 32 MiB of stack by default. GCC 15 enables Zicsr via F;
keep the startup's `gp` initialization enabled for relaxed small-data accesses.
Returning from `main` enters `pass` even for a nonzero return value in the stock
startup. Use `exit(1)` on mismatch and check application output as well as the
exit status. `SIM_UNITS` is a failure timeout (default 20 billion simulation
units, 10 per clock cycle); it is not a wall-clock limit.

## Optional MiCoSoc (different address map and UART)

With the same toolchain and `VEXII_DIR`, set `SOC_MODE=cfu` for the actual
TileLink `VpuCfu` (128-bit registers and MAC, 64-bit bus), **not BitNet**.
Use `SOC_MODE=simd` for `MiCoMultiCyclePlugin` on the same SoC. Both require
`TARGET=vexii_soc`, RV32IMAFC, `SPRAM=1`, two in-place segments at `0x80000000`
and `0x82000000` and unstripped symbols. VPU builds need the matching library's
`__mico_cfu_vlen` marker. The harness uses the SoC's 256 KiB code RAM, a
64 MiB ELF data budget within the sparse port, the stock memory agent with
4 cycles of delay on A and seed 42, and 1 Mbaud UART. `SOC_CYCLES` is a
failure watchdog (default 100,000,000). `SOC_COMMITS` counts from reset release
through the first retired `pass`, excluding the subsequent UART drain. A `fail`,
timeout, unexpected custom-0 class or no matching accelerator activity fails the run.

```bash
SOC_MODE=cfu RTL_WORK="$PWD/output/rtl-cfu" deploy/vexii/rtl/run.sh /absolute/path/to/probe.elf
# No model files needed for the Q8 latency and alignment checks:
python -m deploy.vexii.rtl.soc_bench output/fresh-qk qk
```

The paired benchmark checks application output and dynamic instruction counts
before taking medians. See [Cactus on the CFU](../../../doc/CACTUS_CFU.md) for
the probe, tiny decoder, CQ bit planes, full-model ISA runs and measured limits.

## Optional scheduled VPU (not BitNet)

See [software, hardware profiles and results](../../../doc/MICO_VPU.md).
`vpu-classes.sh` compiles the modified VPU and MiCoSoc sources in the hardware
submodule against the existing `VEXII_DIR` build above. It returns a class
directory to prepend to the existing classpath. Use a fresh `VPU_BUILD` and
`RTL_WORK` after changing dependencies in place. The default `run.sh` still
supports the old 128/128/64 two-register configuration without this overlay.

```bash
export VPU_BUILD="$PWD/output/vpu-classes"
DRIVER=deploy/vexii/rtl
VPU_CLASSES=$("$DRIVER/vpu-classes.sh")
VPU_CLASSES="$VPU_CLASSES" "$DRIVER/check-vpu.sh" both:512:128:4 both:256:64:4:pipe:fast
python -m deploy.vexii.rtl.vpu_bench output/compare-vpu --vlen 512 --mac 128 --regs 4
```

`VPU_MODE=legacy|async|score|chain|both`, `VPU_VLEN`, `VPU_MAC`, `VPU_REGS`
and `VPU_PIPE=0|1` select the SoC implementation when `SOC_MODE=cfu`.
`VPU_MONITOR=1` checks tagged read completions and counts MAC slices while a
source or an independent vector load is outstanding. It is not a bandwidth
counter. The testbench always uses a 64-bit TileLink data path.

#!/usr/bin/env bash
# Exercise positive and failure paths using the actual Vexii Makefile and runtime.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
repo=$(realpath "${1:-.}")
[[ -f $repo/project/MiCo-Lib/targets/vexii.mk ]] || { echo 'usage: check.sh /path/to/MiCo-python' >&2; exit 2; }
export ISA_BUILD=${ISA_BUILD:-$repo/output/cactus-isa}
mkdir -p -- "$ISA_BUILD"
work=$(mktemp -d "$(realpath "$ISA_BUILD")/verify.XXXXXX")
export TMPDIR=$work
echo "[check] artifacts: $work"
rel=$(realpath --relative-to="$repo/project" "$work")
cp "$here/smoke.c" "$here/reject.c" "$here/cfu.c" "$work/"
target=(TARGET=vexii LARGE_RAM=1 OPT=simd)
build() {
    local main=$rel/$1 log=$work/$1-$2.make.log
    # Only the main varies with TEST_NUM. Force its re-link without cleaning.
    make -C "$repo/project" -j4 -W "$main.c" MAIN="$main" BUILD="$rel/objects" \
        "${target[@]}" MARCH=rv32imafc_zifencei TEST_NUM="$2" PROGRAM="$rel/${3:-$1}" \
        compile >"$log" 2>&1 || { echo "build failed: $log" >&2; exit 1; }
}
expect() {
    local rc=0 output
    output=$("$here/run.sh" "$work/$1.elf" 2>&1) || rc=$?
    printf '%s\n' "$output"
    [[ $rc == "$2" && $output == *"$3"* ]] || { echo "expected rc=$2 and '$3'" >&2; exit 1; }
    if [[ $1 == smoke && $rc == 0 ]]; then
        [[ $output == *'dot=-32480 bound=65536 scaled=-8120'* && $output == *'00010000'* &&
           $output == *'smoke OK'* && $output == *'v4s8=8388610 '* ]]
    elif [[ $1 == cfu && $rc == 0 ]]; then
        [[ $output == *"tail=$tail ref=$tail"* && $output == *"bound=$bound"* &&
           $output == *'CFU smoke OK'* && $output == *'cfu_config=2 cfu_load=8 cfu_vdot=4'* &&
           $output == *"CFU_VLEN=$CFU_VLEN "* && $output == *"CFU_VREGS=$regs"* && $output == *' v4s8=0 '* ]]
    elif [[ $1 == wide && $rc == 0 ]]; then
        [[ $output == *'v2.v3=-16256'* && $output == *'cfu_config=1 cfu_load=2 cfu_vdot=1 '* ]]
    elif [[ $1 == strided && $rc == 0 ]]; then
        [[ $output == *'strided OK'* && $output == *'cfu_config=1 cfu_load=4 cfu_vdot=3 '* ]]
    fi
}
if [[ -v CFU_VLEN ]]; then
    case $CFU_VLEN in
        128) tail=-44544; wrong=256 ;;
        256) tail=51328; wrong=128 ;;
        512) tail=1408; wrong=128 ;;
        *) echo 'expected CFU_VLEN=128, 256 or 512' >&2; exit 2 ;;
    esac
    bound=$((CFU_VLEN / 8 * 128 * 128))
    regs=${CFU_VREGS-2}
    case $regs in
        2) schedule=0 ;;
        4) schedule=2 ;;
        *) echo 'expected CFU_VREGS=2 or 4' >&2; exit 2 ;;
    esac
    target=(TARGET=vexii_soc SPRAM=1 RAM_SIZE=256K SPARSE_RAM_SIZE=64M STACK_SIZE=512K
            HEAP_SIZE=0 OPT='cfu ref' VLEN="$CFU_VLEN" VPU_SCHEDULE="$schedule" EXTRA_CFLAGS='-DUSE_GP -fno-builtin')
    build cfu 1
    expect cfu 0 '[isa] PASS'
    CFU_VLEN=96 expect cfu 2 'CFU_VLEN must be'
    CFU_VREGS=3 expect cfu 2 'CFU_VREGS must be'
    (unset CFU_VLEN; CFU_VREGS=4 expect cfu 2 'CFU_VREGS requires CFU_VLEN')
    riscv64-unknown-elf-objcopy --strip-symbol __mico_cfu_vlen --add-symbol "__mico_cfu_vlen=$wrong,global" \
        "$work/cfu.elf" "$work/wrong-vlen.elf"
    expect wrong-vlen 2 "ELF __mico_cfu_vlen does not match CFU_VLEN=$CFU_VLEN"
    riscv64-unknown-elf-objcopy --strip-symbol __mico_cfu_vregs --add-symbol __mico_cfu_vregs=3,global \
        "$work/cfu.elf" "$work/wrong-vregs.elf"
    expect wrong-vregs 2 'invalid or insufficient CFU_VREGS'
    (unset CFU_VLEN CFU_VREGS; expect cfu 2 'TRAP mcause=00000002')
    build cfu 11 strided
    expect strided 0 '[isa] PASS'
    if [[ $regs == 4 ]]; then
        (unset CFU_VREGS; expect strided 2 'insufficient CFU_VREGS')
    else
        CFU_VREGS=4 expect strided 0 '[isa] PASS'
    fi
    # Test the raw bank field independently of ELF metadata, even with older objects.
    build cfu 10 bank-probe
    riscv64-unknown-elf-objcopy --strip-symbol __mico_cfu_vregs "$work/bank-probe.elf" "$work/wide.elf"
    CFU_VREGS=4 expect wide 0 '[isa] PASS'
    (unset CFU_VREGS; expect wide 2 'TRAP mcause=00000002')
    # Preserve the successful cfu.elf and distinguish each failing fixture.
    reject_cfu() {
        build cfu "$1" "cfu-$1"
        expect "cfu-$1" 2 "$2"
    }
    reject_cfu 2 'TRAP mcause=00000002'
    reject_cfu 3 'TRAP mcause=00000002'
    reject_cfu 4 'mtval=80040000'
    reject_cfu 5 'mtval=86000000'
    reject_cfu 6 'TRAP mcause=00000002'
    reject_cfu 7 'TRAP mcause=00000005'
    reject_cfu 8 'TRAP mcause=00000004'
    reject_cfu 9 'TRAP mcause=00000002'
    reject_cfu 12 'TRAP mcause=00000002'
    reject_cfu 13 'TRAP mcause=00000002'
    echo '[check] all CFU cases passed'
    exit 0
fi
build smoke 1
expect smoke 0 '[isa] PASS'
MAX_INSNS=2048 expect smoke 124 '[isa] LIMIT'
riscv64-unknown-elf-objcopy --strip-all "$work/smoke.elf" "$work/stripped.elf"
expect stripped 2 'need unstripped Vexii ELF'
build reject 1; expect reject 2 'TRAP mcause=00000002'
build reject 2; expect reject 1 '(fail) a0=3'
build reject 3; expect reject 1 '(pass) a0=17'
build reject 4; expect reject 2 'mtval=84000000'
build reject 5; TIMEOUT_SEC=1 MAX_INSNS=100000000000 expect reject 124 'timeout:'
echo '[check] all cases passed'

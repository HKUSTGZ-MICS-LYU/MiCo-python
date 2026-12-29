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
        [[ $output == *'tail=-44544 ref=-44544'* && $output == *'bound=262144'* &&
           $output == *'CFU smoke OK'* && $output == *'cfu_config=2 cfu_load=8 cfu_vdot=4'* &&
           $output == *' v4s8=0 '* ]]
    fi
}
if [[ -v CFU_VLEN ]]; then
    [[ $CFU_VLEN == 128 ]] || { echo 'expected CFU_VLEN=128' >&2; exit 2; }
    target=(TARGET=vexii_soc SPRAM=1 RAM_SIZE=256K SPARSE_RAM_SIZE=64M STACK_SIZE=512K
            HEAP_SIZE=0 OPT='cfu ref' VLEN=128 EXTRA_CFLAGS='-DUSE_GP -fno-builtin')
    build cfu 1
    expect cfu 0 '[isa] PASS'
    CFU_VLEN=256 expect cfu 2 'only CFU_VLEN=128 is supported'
    riscv64-unknown-elf-objcopy --strip-symbol __mico_cfu_vlen --add-symbol __mico_cfu_vlen=256,global \
        "$work/cfu.elf" "$work/wrong-vlen.elf"
    expect wrong-vlen 2 'ELF __mico_cfu_vlen does not match CFU_VLEN=128'
    (unset CFU_VLEN; expect cfu 2 'TRAP mcause=00000002')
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

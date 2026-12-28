#!/usr/bin/env bash
# Build the host runner on demand; do not recompile or patch the input ELF.
set -euo pipefail
die() { printf '[isa] %s\n' "$*" >&2; exit 2; }
[[ $# == 1 && -f $1 && -r $1 ]] || die 'usage: run.sh /path/to/unstripped.elf'
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
if [[ -n ${SPIKE_PREFIX:-} ]]; then
    prefix=$SPIKE_PREFIX
elif [[ -n ${CHIPYARD_DIR:-} ]]; then
    prefix=$CHIPYARD_DIR/.conda-env/riscv-tools
elif command -v spike >/dev/null; then
    prefix=$(dirname "$(dirname "$(realpath "$(command -v spike)")")")
else
    die 'set SPIKE_PREFIX to the Spike installation containing include/ and lib/'
fi
[[ -f $prefix/include/riscv/processor.h && -f $prefix/include/fesvr/elfloader.h &&
   -f $prefix/lib/libriscv.so ]] || die "missing Spike headers or libriscv.so in $prefix"
prefix=$(realpath "$prefix")
seconds=${TIMEOUT_SEC:-600}
[[ $seconds =~ ^[1-9][0-9]*$ ]] || die 'TIMEOUT_SEC must be a positive integer'
build=${ISA_BUILD:-$PWD/output/cactus-isa}
mkdir -p -- "$build"
export TMPDIR=$(realpath "$build")
ulimit -c 0
cxx=${CXX:-g++}
key=$(printf '%s\n' "$prefix" "$cxx" | cksum)
exe=$TMPDIR/rv32-spike-${key%% *}
(
    flock 9
    if [[ ! -x $exe || $here/rv32.cc -nt $exe || $here/run.sh -nt $exe || $prefix/lib/libriscv.so -nt $exe ]]; then
        # Chipyard's Spike may need a newer libstdc++ than the host compiler.
        libdirs=(-L"$prefix/lib" -Wl,-rpath,"$prefix/lib")
        if [[ -e $prefix/../lib/libstdc++.so ]]; then
            libdirs+=(-L"$prefix/../lib" -Wl,-rpath,"$prefix/../lib")
        fi
        "$cxx" -std=c++17 -O3 -Wall -Wextra -isystem "$prefix/include" \
            "${libdirs[@]}" -o "$exe" "$here/rv32.cc" -lriscv || die 'host runner build failed'
    fi
) 9>"$TMPDIR/compile.lock"
exec timeout --verbose --kill-after=5s "${seconds}s" "$exe" "$1"

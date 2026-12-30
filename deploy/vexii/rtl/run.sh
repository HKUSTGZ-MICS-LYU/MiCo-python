#!/usr/bin/env bash
# TARGET=vexii by default; SOC_MODE=cfu|simd selects the two-bank MiCoSoc.
set -euo pipefail
fail() { printf 'vexii-rtl: %s\n' "$*" >&2; exit 2; }
[[ $# == 1 && -f $1 && -r $1 ]] || fail "usage: VEXII_DIR=/path/to/VexiiMico $0 /path/to/model.elf"
elf=$(realpath -- "$1")
here=$(dirname -- "$(realpath -- "$0")")
case ${SOC_MODE:-} in
  '') src=$here/CactusSim.scala ;;
  cfu|simd) src=$here/CactusSocSim.scala ;;
  *) fail 'SOC_MODE must be cfu or simd' ;;
esac
hw=$(realpath -e -- "${VEXII_DIR:?set VEXII_DIR to the built VexiiMico checkout}")
work=$(realpath -m -- "${RTL_WORK:-$PWD/output/vexii-rtl}")
[[ $work != "$hw" && $work != "$hw"/* ]] || fail 'set RTL_WORK outside VEXII_DIR'
[[ $work != *[[:space:]]* ]] || fail 'Spinal needs a work directory without spaces'
[[ ${SIM_UNITS:-20000000000} =~ ^[1-9][0-9]*$ ]] || fail 'SIM_UNITS must be a positive integer'

if [[ -z ${JAVA_HOME:-} ]]; then
  javac=$(command -v javac) || fail 'set JAVA_HOME to a JDK with JNI headers'
  JAVA_HOME=$(dirname "$(dirname "$(realpath "$javac")")")
fi
export JAVA_HOME
[[ -x $JAVA_HOME/bin/java && -f $JAVA_HOME/include/jni.h ]] || fail 'JAVA_HOME must point to a JDK, not a JRE'
command -v verilator >/dev/null || fail 'verilator not on PATH'
cpfile="$hw/target/streams/runtime/fullClasspath/_global/streams/export"
classpath=${VEXII_CLASSPATH:-}
if [[ -z $classpath ]]; then
  [[ -s $cpfile ]] || fail 'build with sbt compile "export Runtime / fullClasspath" or set VEXII_CLASSPATH'
  classpath=$(<"$cpfile")
fi
if [[ -n ${VPU_CLASSES:-} ]]; then
  [[ ${SOC_MODE:-} == cfu && -f $VPU_CLASSES/vexiiriscv/soc/mico/VpuCfu.class ]] || fail 'expected VPU_CLASSES overlay and SOC_MODE=cfu'
  classpath="$(realpath "$VPU_CLASSES"):$classpath"
fi
IFS=: read -ra entries <<<"$classpath"
plugin=''
for entry in "${entries[@]}"; do
  [[ $entry == /* && -r $entry ]] || fail "expected absolute, readable classpath entry: $entry"
  case $entry in
    */spinalhdl-idsl-plugin*.jar) plugin=$entry ;;
  esac
done
[[ -n $plugin ]] || fail 'missing SpinalHDL IDSL compiler plugin JAR in classpath'

mkdir -p "$work"
cd "$work"
exec 9>sim.lock
flock 9
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache"
export CCACHE_DIR="$XDG_CACHE_HOME/ccache" CCACHE_TEMPDIR="$TMPDIR"
mkdir -p "$HOME" "$TMPDIR"
# OSHI may give Spinal the host's CPU count even under a CPU quota.
export SPINAL_MAKE_CMD="$work/make-limited"
printf '%s\n' '#!/bin/sh' 'exec make "$@" -j4' >"$SPINAL_MAKE_CMD"
chmod +x "$SPINAL_MAKE_CMD"
key=$({ sha256sum "$src"; printf '%s\n' "$classpath" "$JAVA_HOME"; } | sha256sum)
classes="$work/classes-${key%% *}"
java=("$JAVA_HOME/bin/java" -XX:ActiveProcessorCount=4 -XX:-UsePerfData -Xmx5g -Xss4m
      -Duser.home="$HOME" -Djava.io.tmpdir="$TMPDIR" -cp "$classes:$classpath")
if [[ ! -f $classes/.compiled ]]; then
  mkdir -p "$classes"
  "${java[@]}" scala.tools.nsc.Main -usejavacp -language:reflectiveCalls -Xplugin:"$plugin" -d "$classes" "$src"
  touch "$classes/.compiled"
fi
if [[ -n ${SOC_MODE:-} ]]; then
  exec "${java[@]}" CactusSocSim "$SOC_MODE" "$elf" "${SOC_CYCLES:-100000000}"
fi
# A 10-unit clock period; use only a failure watchdog, never --pass-after.
exec "${java[@]}" CactusSim --xlen 32 --with-rvc --with-rvm --with-rva --with-rvf \
  --with-late-alu --allow-bypass-from 0 --div-radix 4 --lsu-l1 --fetch-l1 --with-btb \
  --performance-counters 0 --mico --mico-width 32 \
  --region base=80000000,size=4000000,main=1,exe=1 \
  --region base=10000000,size=10000000,main=0,exe=0 \
  --load-elf "$elf" --no-stdin --no-rvls-check --print-stats --fail-after "${SIM_UNITS:-20000000000}"

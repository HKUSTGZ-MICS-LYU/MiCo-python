#!/usr/bin/env bash
# Compile the standalone TileLink + CFU test against a matching Vexii build.
# Example: VPU_CLASSES=/path/to/overlay VEXII_DIR=/path/to/built/VexiiMico \
#   deploy/vexii/rtl/check-vpu.sh score:256:128:4 both:512:128:4
set -euo pipefail
here=$(dirname "$(realpath "$0")")
hw=$(realpath -e "${VEXII_DIR:?set VEXII_DIR to a compiled VexiiMico tree}")
work=$(realpath -m "${RTL_WORK:-$PWD/output/vpu-hazards}")
[[ $work != "$hw" && $work != "$hw"/* && $work != *[[:space:]]* ]] || exit 2
cp=${VEXII_CLASSPATH:-}
if [[ -z $cp ]]; then cp=$(<"$hw/target/streams/runtime/fullClasspath/_global/streams/export"); fi
if [[ -n ${VPU_CLASSES:-} ]]; then
    [[ -f $VPU_CLASSES/vexiiriscv/soc/mico/VpuCfu.class ]] || { echo 'Bad VPU_CLASSES' >&2; exit 2; }
    cp="$(realpath -e "$VPU_CLASSES"):$cp"
fi
IFS=: read -ra entries <<<"$cp"
for entry in "${entries[@]}"; do
    [[ $entry = /* && -r $entry ]] || { echo "Bad classpath entry: $entry" >&2; exit 2; }
    if [[ $entry == */spinalhdl-idsl-plugin*.jar ]]; then plugin=$entry; fi
done
export JAVA_HOME=${JAVA_HOME:-$(dirname "$(dirname "$(realpath "$(command -v javac)")")")}
mkdir -p "$work"
cd "$work"
exec 9>sim.lock; flock 9
export HOME="$work/home" TMPDIR="$work/tmp" XDG_CACHE_HOME="$work/home/.cache"
export CCACHE_DIR="$XDG_CACHE_HOME/ccache" CCACHE_TEMPDIR="$TMPDIR" SPINAL_MAKE_CMD="$work/make-limited"
mkdir -p classes "$HOME" "$TMPDIR"
printf '%s\n' '#!/bin/sh' 'exec make "$@" -j2' >"$SPINAL_MAKE_CMD"
chmod +x "$SPINAL_MAKE_CMD"
java=("$JAVA_HOME/bin/java" -XX:ActiveProcessorCount=2 -XX:-UsePerfData -Xmx2g -Xss4m
      -Duser.home="$HOME" -Djava.io.tmpdir="$TMPDIR" -cp "$work/classes:$cp")
"${java[@]}" scala.tools.nsc.Main -usejavacp -language:reflectiveCalls -Xplugin:"${plugin:?missing IDSL JAR}" \
    -d classes "$here/VpuHazards.scala"
if (($# == 0)); then
    set -- legacy:128:128:2 legacy:256:128:2:fast legacy:128:128:4:pipe:fast async:256:128:2 \
        score:256:128:4 chain:512:128:2 both:512:128:4 both:256:64:4:pipe both:256:128:4:pipe:fast
fi
exec "${java[@]}" VpuHazards "$@"

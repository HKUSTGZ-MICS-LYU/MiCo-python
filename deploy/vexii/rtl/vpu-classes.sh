#!/usr/bin/env bash
# Compile the changed MiCoSoc sources against an existing Vexii/Spinal build.
# No writes to either the source checkout or the classpath dependency tree.
set -euo pipefail
here=$(dirname "$(realpath "$0")")
hw=$(realpath "${VPU_SRC_DIR:-$here/../../../hw/VexiiMico}")
src=$hw/src/main/scala/vexiiriscv/soc/mico
cp=${VEXII_CLASSPATH:-}
if [[ -z $cp ]]; then cp=$(<"${VEXII_DIR:?set VEXII_DIR}/target/streams/runtime/fullClasspath/_global/streams/export"); fi
IFS=: read -ra entries <<< "$cp"
plugin=''
for f in "${entries[@]}"; do
    [[ $f == /* && -r $f ]] || { echo "unreadable classpath entry $f" >&2; exit 2; }
    if [[ $f == */spinalhdl-idsl-plugin*.jar ]]; then plugin=$f; fi
done
[[ -n $plugin ]] || { echo 'missing IDSL plugin' >&2; exit 2; }
sources=("$src"/{VpuCfu,TilelinkVpuCfuFiber,MiCoSocParam,MiCoSoc}.scala "$here/VpuGen.scala")
key=$({ sha256sum "${sources[@]}"; printf '%s\n' "$cp" "${JAVA_HOME:?set JAVA_HOME}"; } | sha256sum)
classes=$(realpath -m "${VPU_BUILD:-$PWD/output/vpu-classes}/${key%% *}")
mkdir -p "$classes"
exec 9>"$classes/lock"; flock 9
java=("$JAVA_HOME/bin/java" -XX:ActiveProcessorCount=4 -Xmx4g -Xss8m -XX:-UsePerfData)
if [[ ! -f $classes/.compiled ]]; then
    "${java[@]}" -cp "$cp" scala.tools.nsc.Main -usejavacp -language:reflectiveCalls \
        -Xplugin:"$plugin" -Xplugin-require:idsl-plugin -d "$classes" "${sources[@]}" >&2
    touch "$classes/.compiled"
fi
if [[ $# == 0 ]]; then
    printf '%s\n' "$classes"
else
    "${java[@]}" -cp "$classes:$cp" VpuGen "$@"
fi

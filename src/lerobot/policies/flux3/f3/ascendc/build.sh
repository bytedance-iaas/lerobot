#!/bin/bash
set -e
A=/usr/local/Ascend/ascend-toolkit/latest
SRC="${1:-band3d.cpp}"; OUT="${2:-libband3d.so}"; ARCH="${ARCH:-dav-3510}"; ST="${ST:-3}"
$A/bin/bisheng --asc-aicore-lang -O3 -std=c++17 -fPIC -shared \
  --npu-arch="${ARCH}" -DSTAGE="${ST}" -DPHASE="${PH:-3}" -DORG="${ORG:-4}" -DREDKB="${REDKB:-32}" -DNV="${NV:-80}" -DCHUNK="${CHUNK:-${NV:-80}}" -DSHIFT="${SHIFT:-1}" -DBAND="${BAND:-0}" -DL2PROBE="${L2PROBE:-0}" -DBANDFULL="${BANDFULL:-0}" -DQKL1="${QKL1:-0}" -DQKDUMP="${QKDUMP:-0}" -DBFSTAGE="${BFSTAGE:-3}" -DBFALIGN="${BFALIGN:-0}" -DTM="${TM:-64}" -DSUB2="${SUB2:-0}" -DVMATH="${VMATH:-1}" -DDB="${DB:-1}" -DBN="${BN:-0}" -DVAR="${VAR:-2}" -DAT_FLAG="${AT:-false}" -DBT_FLAG="${BT:-false}" \
  -I$A/asc/include -I$A/asc/include/adv_api -I$A/asc/include/lib -I$A/asc/include/basic_api -I$A/asc/include/interface \
  -I$A/asc/include/tensor_api -I$A/asc/include/utils -I$A/runtime/include \
  -L$A/x86_64-linux/lib64 -lruntime -lascendcl -o "$OUT" "$SRC"
# 把解析后的旋钮落到旁文件里。run_mm.py 据此拒绝"构建失败后测到上一次产物"
# —— 今晚发生过一次,四个 arm 编译全失败却各自打印了同一个旧二进制的时间,
# 而年龄门禁拦不住它:旧 .so 刚构建过。年龄能判"老",判不了"不是这份源码/旗标"。
{
  echo "QKDUMP=${QKDUMP:-0} QKL1=${QKL1:-0} BANDFULL=${BANDFULL:-0} BFSTAGE=${BFSTAGE:-3} STAGE=$ST PHASE=${PH:-3} ORG=${ORG:-4} REDKB=${REDKB:-32} NV=${NV:-80} CHUNK=${CHUNK:-${NV:-80}}"
  echo "SHIFT=${SHIFT:-1} BAND=${BAND:-0} L2PROBE=${L2PROBE:-0}"
  echo "TM=${TM:-64} SUB2=${SUB2:-0} VMATH=${VMATH:-1} DB=${DB:-1} BN=${BN:-0} VAR=${VAR:-2}"
} | tr ' ' '\n' | grep '=' > "$OUT.flags"
echo "built $OUT (STAGE=$ST, arch=$ARCH)"

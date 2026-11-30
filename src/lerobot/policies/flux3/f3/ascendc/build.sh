#!/bin/bash
set -e
A=/usr/local/Ascend/ascend-toolkit/latest
SRC="${1:-band3d.cpp}"; OUT="${2:-libband3d.so}"; ARCH="${ARCH:-dav-3510}"; ST="${ST:-3}"
$A/bin/bisheng --asc-aicore-lang -O3 -std=c++17 -fPIC -shared \
  --npu-arch="${ARCH}" -DSTAGE="${ST}" -DPHASE="${PH:-3}" -DORG="${ORG:-4}" -DREDKB="${REDKB:-32}" -DNV="${NV:-80}" -DTM="${TM:-64}" -DSUB2="${SUB2:-0}" -DVMATH="${VMATH:-1}" -DDB="${DB:-1}" -DBN="${BN:-0}" -DVAR="${VAR:-2}" -DAT_FLAG="${AT:-false}" -DBT_FLAG="${BT:-false}" \
  -I$A/asc/include -I$A/asc/include/adv_api -I$A/asc/include/lib -I$A/asc/include/basic_api -I$A/asc/include/interface \
  -I$A/asc/include/tensor_api -I$A/asc/include/utils -I$A/runtime/include \
  -L$A/x86_64-linux/lib64 -lruntime -lascendcl -o "$OUT" "$SRC"
echo "built $OUT (STAGE=$ST, arch=$ARCH)"

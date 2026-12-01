#!/bin/bash
set -e
A=/usr/local/Ascend/ascend-toolkit/latest
$A/bin/bisheng --asc-aicore-lang -O3 -std=c++17 -fPIC -shared \
  --npu-arch="${ARCH:-dav-3510}" -DL1DST="${L1DST:-1}" \
  -I$A/asc/include -I$A/asc/include/adv_api -I$A/asc/include/lib -I$A/asc/include/basic_api \
  -I$A/asc/include/interface -I$A/asc/include/tensor_api -I$A/asc/include/utils -I$A/runtime/include \
  -L$A/x86_64-linux/lib64 -lruntime -lascendcl -o libmml1.so mml1.cpp
echo "built libmml1.so (L1DST=${L1DST:-1})"

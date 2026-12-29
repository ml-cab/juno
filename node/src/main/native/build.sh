#!/usr/bin/env bash
# Builds Juno's native CPU kernels for Linux x86-64 into the node module's resources. Run it after changing a source
# here and commit the result with the change: a Maven build needs no C compiler. Needs GCC 12 or later (AVX-VNNI).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="../resources/cab/ml/juno/node/linux-x86_64/libjuno_cpu.so"
mkdir -p "$(dirname "$OUT")"
"${CC:-gcc}" -std=c11 -O3 -Wall -Wextra -Werror -fPIC -fvisibility=hidden -ffreestanding -fno-ident -fcf-protection=none \
  -shared -nostdlib -s -Wl,--build-id=none,-z,noexecstack,-z,relro,-z,now -o "$OUT" juno_cpu.c -lgcc
if nm -D --undefined-only "$OUT" | grep -q .; then
  echo "undefined symbols:" >&2
  nm -D --undefined-only "$OUT" >&2
  exit 1
fi
sha256sum "$OUT"

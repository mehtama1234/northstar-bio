#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export OMP_WAIT_POLICY=PASSIVE

mkdir -p build lib results site

echo "================================================================"
echo "GATE 1: Frozen FP64 Biophysical Oracle Integrity (ORACLE.sha256)"
echo "================================================================"
sha256sum -c ORACLE.sha256

echo "================================================================"
echo "GATE 2: Strict -Werror Build, Oracle Tests, C ABI & Python SDK"
echo "================================================================"
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Werror -I. \
    tests/test_oracle.cpp -o build/test_oracle
./build/test_oracle

g++ -std=c++20 -O3 -march=native -fopenmp -fPIC -shared -Wall -Wextra -Werror -I. \
    cabi/northstar_bio_cabi.cpp -o lib/libnorthstar_bio.so
python3 tests/test_cabi_v1.py

echo "================================================================"
echo "GATE 3: Full Silicon Benchmark, JSON Audit & Zero-CDN Dashboard"
echo "================================================================"
g++ -std=c++20 -O3 -march=native -fopenmp -Wall -Wextra -Werror -I. \
    bench/bench_bio.cpp -o build/bench_bio
./build/bench_bio --out results/bio_v1_results.json
python3 scripts/generate_dashboard.py

echo "================================================================"
echo "GATE 4: ASan + UBSan Memory & Undefined Behavior Audit"
echo "================================================================"
g++ -std=c++20 -O1 -g -march=native -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. tests/test_oracle.cpp -o build/test_oracle_san
./build/test_oracle_san

g++ -std=c++20 -O1 -g -march=native -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Wall -Wextra -Werror -I. bench/bench_bio.cpp -o build/bench_bio_san
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    ./build/bench_bio_san --smoke

echo "================================================================"
echo "ALL 4 NORTHSTAR-BIO GATES PASSED!"
echo "================================================================"

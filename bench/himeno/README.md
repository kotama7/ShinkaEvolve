# Himeno Benchmark (CPU/OpenMP)

This directory contains a minimal Himeno-style 3D Jacobi stencil
implementation used by ShinkaEvolve for performance optimization.

## Layout
- `include/`: Shared headers (`himeno_config.hpp`, `himeno.hpp`)
- `src/`: Reference kernel, baseline optimized kernel, and shared utilities
- `tools/run_himeno.cpp`: CLI entry point that reports JSON results

## Building the CLI
```
g++ -std=c++17 -O3 \
  bench/himeno/src/himeno_common.cpp \
  bench/himeno/src/himeno_reference.cpp \
  bench/himeno/src/himeno_optimized.cpp \
  bench/himeno/tools/run_himeno.cpp \
  -I bench/himeno/include \
  -o run_himeno
```
Add `-fopenmp` if your compiler supports OpenMP.

## Running
```
./run_himeno --mode both --size XS --iters 50 --threads 4 --warmup 2 --repeat 3 --output json
```
Example JSON line:
```
{"mode":"optimized","seconds":1.234,"mflops":5678.9,"gosa":0.00123,"checksum":123456.0,"valid":true}
```

The CLI runs the reference kernel to gate correctness, and `valid` is
set `false` if `gosa`/`checksum` deviate beyond `eps`.

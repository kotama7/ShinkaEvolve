# Himeno Benchmark Example

This example wires the Himeno benchmark into ShinkaEvolve. The evaluation
script compiles your optimized translation unit together with the
reference kernel and the `run_himeno` CLI, executes it, and reports
MFLOPS as fitness (invalid runs receive zero).

## Quickstart
```
python examples/himeno/evaluate.py \
  --program_path bench/himeno/src/himeno_optimized.cpp \
  --results_dir /tmp/himeno_run \
  --size XS --iters 60 --threads 4 --mode optimized
cat /tmp/himeno_run/metrics.json
```

To launch an evolution run with Hydra defaults:
```
shinka_launch variant=himeno_example
```

Tuning knobs are exposed via CLI flags: `--size`, `--iters`, `--threads`,
`--warmup`, `--repeat`, and `--eps`. Use `--size custom` together with
`--imax/--jmax/--kmax` for custom grids.

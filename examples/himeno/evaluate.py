"""
Evaluation harness for the Himeno benchmark integration.

This script compiles the optimized translation unit provided via
`program_path` together with the reference kernel and the `run_himeno`
CLI, executes it, and writes `metrics.json` / `correct.json` into
`results_dir` so ShinkaEvolve can ingest the fitness signal.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_ROOT = REPO_ROOT / "bench" / "himeno"
INCLUDE_DIR = BENCH_ROOT / "include"
COMMON_SRC = BENCH_ROOT / "src" / "himeno_common.cpp"
REFERENCE_SRC = BENCH_ROOT / "src" / "himeno_reference.cpp"
CLI_SRC = BENCH_ROOT / "tools" / "run_himeno.cpp"


@dataclass
class HimenoRunConfig:
    size: str = "XS"
    imax: Optional[int] = None
    jmax: Optional[int] = None
    kmax: Optional[int] = None
    iters: int = 50
    threads: int = 1
    warmup: int = 2
    repeat: int = 3
    eps: float = 1e-8
    mode: str = "optimized"


def _default_compiler() -> str:
    return "g++"


def _build_compile_cmd(
    program_path: Path,
    output_path: Path,
    compiler: str,
    extra_flags: Optional[List[str]],
    with_openmp: bool,
) -> List[str]:
    cmd: List[str] = [
        compiler,
        "-std=c++17",
        "-O3",
        "-I",
        str(INCLUDE_DIR),
        str(COMMON_SRC),
        str(REFERENCE_SRC),
        str(program_path),
        str(CLI_SRC),
        "-o",
        str(output_path),
    ]
    if with_openmp:
        cmd.insert(3, "-fopenmp")
    if extra_flags:
        cmd[3:3] = extra_flags
    return cmd


def compile_runner(
    program_path: Path,
    output_path: Path,
    compiler: str,
    extra_flags: Optional[List[str]],
    results_dir: Path,
) -> Tuple[bool, str]:
    """
    Compile the Himeno CLI; retry without OpenMP if the flag is unsupported.
    Returns (success, log_output).
    """
    attempts = [(True, "with OpenMP"), (False, "without OpenMP")]
    compile_log: List[str] = []

    for use_openmp, label in attempts:
        cmd = _build_compile_cmd(
            program_path, output_path, compiler, extra_flags, use_openmp
        )
        compile_log.append(f"Compiling ({label}): {' '.join(cmd)}")
        try:
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )
        except FileNotFoundError:
            return False, f"Compiler '{compiler}' not found"

        compile_log.append(proc.stdout)
        compile_log.append(proc.stderr)

        if proc.returncode == 0:
            (results_dir / "build_cmd.txt").write_text(" ".join(cmd))
            return True, "\n".join(compile_log)

    return False, "\n".join(compile_log)


def run_himeno_binary(
    binary_path: Path, run_cfg: HimenoRunConfig
) -> Tuple[int, str, str]:
    cmd: List[str] = [
        str(binary_path),
        "--size",
        run_cfg.size,
        "--iters",
        str(run_cfg.iters),
        "--threads",
        str(run_cfg.threads),
        "--warmup",
        str(run_cfg.warmup),
        "--repeat",
        str(run_cfg.repeat),
        "--eps",
        str(run_cfg.eps),
        "--mode",
        run_cfg.mode,
        "--output",
        "json",
    ]
    if run_cfg.size.lower() == "custom":
        if run_cfg.imax is None or run_cfg.jmax is None or run_cfg.kmax is None:
            raise ValueError("Custom size requires imax/jmax/kmax")
        cmd.extend(
            [
                "--imax",
                str(run_cfg.imax),
                "--jmax",
                str(run_cfg.jmax),
                "--kmax",
                str(run_cfg.kmax),
            ]
        )

    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def parse_runner_output(raw_stdout: str) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    for line in raw_stdout.strip().splitlines():
        if not line.strip():
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return results


def pick_optimized_result(results: List[Dict[str, object]]) -> Dict[str, object]:
    for item in results:
        if item.get("mode") == "optimized":
            return item
    return results[0] if results else {}


def save_json(path: Path, payload: Dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2))


def evaluate_candidate(
    program_path: Path,
    results_dir: Path,
    run_cfg: HimenoRunConfig,
    compiler: str,
    extra_flags: Optional[List[str]],
) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    binary_path = results_dir / "run_himeno"
    if not program_path.exists():
        metrics = {
            "combined_score": 0.0,
            "seconds": 0.0,
            "mflops": 0.0,
            "gosa": 0.0,
            "checksum": 0.0,
            "valid": False,
            "error": f"Program not found: {program_path}",
        }
        correct_payload = {
            "correct": False,
            "error": metrics["error"],
        }
        save_json(results_dir / "metrics.json", metrics)
        save_json(results_dir / "correct.json", correct_payload)
        return
    compile_ok, compile_log = compile_runner(
        program_path, binary_path, compiler, extra_flags, results_dir
    )
    (results_dir / "build.log").write_text(compile_log)

    metrics: Dict[str, object] = {}
    correct_payload: Dict[str, object] = {"correct": False, "error": ""}

    if not compile_ok:
        metrics = {
            "combined_score": 0.0,
            "seconds": 0.0,
            "mflops": 0.0,
            "gosa": 0.0,
            "checksum": 0.0,
            "valid": False,
            "error": "Compilation failed",
        }
        correct_payload["error"] = "Compilation failed; see build.log"
        save_json(results_dir / "metrics.json", metrics)
        save_json(results_dir / "correct.json", correct_payload)
        return

    return_code, stdout, stderr = run_himeno_binary(binary_path, run_cfg)
    (results_dir / "job_log.out").write_text(stdout)
    (results_dir / "job_log.err").write_text(stderr)

    parsed = parse_runner_output(stdout)
    if return_code != 0 or not parsed:
        metrics = {
            "combined_score": 0.0,
            "seconds": 0.0,
            "mflops": 0.0,
            "gosa": 0.0,
            "checksum": 0.0,
            "valid": False,
            "error": f"run_himeno exited with code {return_code}",
        }
        correct_payload["error"] = metrics["error"]
        save_json(results_dir / "metrics.json", metrics)
        save_json(results_dir / "correct.json", correct_payload)
        return

    chosen = pick_optimized_result(parsed)
    valid = bool(chosen.get("valid", False))
    metrics = {
        "combined_score": float(chosen.get("mflops", 0.0)) if valid else 0.0,
        "seconds": float(chosen.get("seconds", 0.0)),
        "mflops": float(chosen.get("mflops", 0.0)),
        "gosa": float(chosen.get("gosa", 0.0)),
        "checksum": float(chosen.get("checksum", 0.0)),
        "valid": valid,
    }
    if len(parsed) > 1:
        metrics["reference"] = parsed[0]
        metrics["optimized"] = chosen

    correct_payload["correct"] = valid
    correct_payload["error"] = "" if valid else "Validation failed"

    save_json(results_dir / "metrics.json", metrics)
    save_json(results_dir / "correct.json", correct_payload)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Himeno benchmark program")
    parser.add_argument(
        "--program_path",
        type=str,
        default=str(BENCH_ROOT / "src" / "himeno_optimized.cpp"),
        help="Path to optimized translation unit to compile",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Directory to store metrics.json and correct.json",
    )
    parser.add_argument(
        "--size",
        type=str,
        default="XS",
        help="Problem size preset (XS/S/M/L/custom)",
    )
    parser.add_argument("--imax", type=int, default=None, help="Custom imax")
    parser.add_argument("--jmax", type=int, default=None, help="Custom jmax")
    parser.add_argument("--kmax", type=int, default=None, help="Custom kmax")
    parser.add_argument("--iters", type=int, default=50, help="Jacobi iterations")
    parser.add_argument(
        "--threads",
        type=int,
        default=1,
        help="Threads for OpenMP (if available)",
    )
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations")
    parser.add_argument("--repeat", type=int, default=3, help="Measurement repeats")
    parser.add_argument(
        "--eps", type=float, default=1e-8, help="Correctness tolerance for gosa/check"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="optimized",
        choices=["reference", "optimized", "both"],
        help="run_himeno mode to execute",
    )
    parser.add_argument(
        "--compiler", type=str, default=_default_compiler(), help="C++ compiler"
    )
    parser.add_argument(
        "--extra_cxx_flags",
        type=str,
        default="",
        help="Additional compiler flags (space separated)",
    )
    return parser.parse_args()


def main(
    program_path: str,
    results_dir: str,
    size: str = "XS",
    imax: Optional[int] = None,
    jmax: Optional[int] = None,
    kmax: Optional[int] = None,
    iters: int = 50,
    threads: int = 1,
    warmup: int = 2,
    repeat: int = 3,
    eps: float = 1e-8,
    mode: str = "optimized",
    compiler: str = _default_compiler(),
    extra_cxx_flags: str = "",
) -> None:
    run_cfg = HimenoRunConfig(
        size=size,
        imax=imax,
        jmax=jmax,
        kmax=kmax,
        iters=iters,
        threads=threads,
        warmup=warmup,
        repeat=repeat,
        eps=eps,
        mode=mode,
    )
    extra_flags = [flag for flag in extra_cxx_flags.split() if flag]
    evaluate_candidate(
        Path(program_path),
        Path(results_dir),
        run_cfg,
        compiler=compiler,
        extra_flags=extra_flags,
    )


if __name__ == "__main__":
    args = parse_args()
    main(
        program_path=args.program_path,
        results_dir=args.results_dir,
        size=args.size,
        imax=args.imax,
        jmax=args.jmax,
        kmax=args.kmax,
        iters=args.iters,
        threads=args.threads,
        warmup=args.warmup,
        repeat=args.repeat,
        eps=args.eps,
        mode=args.mode,
        compiler=args.compiler,
        extra_cxx_flags=args.extra_cxx_flags,
    )

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="hc3d", description="HouseCorr3D CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("bench", help="Run a benchmark (e.g. hc3d bench --config src/configs/bench/hc3d_crsp3d_object_pair_nn.yaml)")
    p_bench.add_argument(
        "--config", required=True, type=Path, metavar="YAML",
        help="Path to bench config YAML",
    )

    args = parser.parse_args(argv)

    if args.command == "bench":
        import yaml
        from housecorr3dv2.bench.bench import _REGISTRY_BENCHES, _ensure_bench_imported

        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        bench_name = (cfg.get("bench") or {}).get("class_name", "ObjectPairBench")
        _ensure_bench_imported(bench_name)
        if bench_name not in _REGISTRY_BENCHES:
            raise KeyError(
                f"Unknown bench '{bench_name}'. Registered: {sorted(_REGISTRY_BENCHES)}"
            )
        _REGISTRY_BENCHES[bench_name].eval_cli(args.config)

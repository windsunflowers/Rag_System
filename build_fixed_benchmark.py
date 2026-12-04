"""Build the explicit 100-case benchmark; never called automatically by the UI."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_system.services.fixed_benchmark import BENCHMARK_ID, DEFAULT_BENCHMARK_PATH, PROJECT_ROOT, build_fixed_benchmark
from rag_system.services.benchmark_plan import BENCHMARK_VERSION


def main():
    parser = argparse.ArgumentParser(description="根据 medical.json 构建版本化的固定 100 题")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "medical.json")
    parser.add_argument("--output", type=Path, default=DEFAULT_BENCHMARK_PATH)
    parser.add_argument("--benchmark-id", default=BENCHMARK_ID)
    parser.add_argument("--version", default=BENCHMARK_VERSION)
    parser.add_argument("--overwrite", action="store_true", help="明确允许替换已有题集；变更数据时建议使用新文件名")
    args = parser.parse_args()
    if args.output.exists() and not args.overwrite:
        parser.error("题集已存在；请指定新输出文件，或使用 --overwrite 明确更新")
    dataset = build_fixed_benchmark(args.source, benchmark_id=args.benchmark_id, version=args.version)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dataset, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Saved {dataset['case_count']} cases / {dataset['disease_count']} diseases: {args.output}")


if __name__ == "__main__":
    main()

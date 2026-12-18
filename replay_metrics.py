"""Recompute the published metrics offline, without model downloads."""
import csv
import json
from collections import Counter

from pathlib import Path



ROOT = Path(__file__).resolve().parent


def report():
    record = json.loads((ROOT / "rag_result.json").read_text(encoding="utf8"))
    with (ROOT / "rag_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row, case in zip(rows, record["tests"], strict=True):
        if (row["问题"], row["实际"], row["最终通过"], row["生成状态"]) != (
            case["q"], case["choice"], str(case["passed"]), case["status"]
        ):
            raise ValueError(f"Inconsistent replay for {case['q']}")
    rules = [r for r in rows if r["目标"].startswith("Q")]

    def hits(column, k):
        return sum(r["目标"] in r[column].split(" / ")[:k] for r in rules)

    return {
        "cases": len(rows),
        "passed": sum(r["最终通过"] == "True" for r in rows),
        "status": dict(Counter(r["生成状态"] for r in rows)),
        "rules": len(rules),
        "fusion_top1": hits("重排前", 1),
        "reranked_top1": hits("重排后", 1),
        "reranked_top3": hits("重排后", 3),
        "failures": [(r["目标"], r["实际"]) for r in rows if r["最终通过"] != "True"],
    }


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))

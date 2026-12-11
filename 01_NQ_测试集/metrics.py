"""NQ 检索评测指标计算脚本。

给定 run_transfer.py 产出的 jsonl 结果文件，计算：
  R@1 / R@5 / R@10 / R@100（initial 与 refine 后 final）
  MRR（initial / final）
  verify acc、refine 改善/恶化、失败子集救回、EM

用法：
  python metrics.py /path/to/transfer_xxx_shard*.jsonl [多个文件用空格分隔]
  # 或通配符（shell 展开）：
  python metrics.py outputs/transfer_sqr_text_s1_shard*.jsonl
"""
import json
import re
import sys

import numpy as np


def norm_text(s):
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return s


def em_score(pred, answers):
    p = norm_text(pred)
    return float(any(p == norm_text(a) for a in answers))


def main():
    files = sys.argv[1:]
    if not files:
        print("用法: python metrics.py <结果jsonl文件...>")
        sys.exit(1)

    rows = []
    for f in files:
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    n = len(rows)
    if n == 0:
        print("没有读到数据")
        return

    def hit(col, k):
        return np.mean([0 < (r.get(col) or -1) <= k for r in rows])

    def mrr(col):
        vals = []
        for r in rows:
            rk = r.get(col) or -1
            vals.append(1.0 / rk if rk > 0 else 0.0)
        return np.mean(vals)

    turns = [(r, t) for r in rows for t in r.get("turns", [])]
    verify = np.mean([t["verify_correct"] for r, t in turns]) if turns else float("nan")

    refined = [r for r in rows if r.get("refined")]
    impr = sum(1 for r in refined
               if (r.get("rank_after_refine") or -1) > 0
               and (r["rank_initial"] == -1 or r["rank_after_refine"] < r["rank_initial"]))
    degr = sum(1 for r in refined
               if (r["rank_initial"] or 0) > 0
               and (r.get("rank_after_refine") or 10**9) > r["rank_initial"])
    fail = [r for r in rows if r["rank_initial"] != 1]
    rescued = sum(1 for r in fail if (r.get("rank_after_refine") or -1) == 1)

    em = np.mean([em_score(r.get("final_answer", ""), r.get("answers", []))
                  if r.get("final_matched_pred") else 0.0 for r in rows])

    print(f"样本数: {n}")
    print(f"{'指标':<12} {'initial':>10} {'final':>10}")
    for k, name in [(1, "R@1"), (5, "R@5"), (10, "R@10"), (100, "R@100")]:
        print(f"{name:<12} {hit('rank_initial', k):>10.4f} {hit('rank_final', k):>10.4f}")
    print(f"{'MRR':<12} {mrr('rank_initial'):>10.4f} {mrr('rank_final'):>10.4f}")
    print()
    print(f"verify acc:  {verify:.4f}")
    print(f"refine 触发: {len(refined)}  | 改善 {impr} / 恶化 {degr}")
    print(f"失败子集(rank!=1)救回 rank1: {rescued}")
    print(f"EM: {em:.4f}")


if __name__ == "__main__":
    main()

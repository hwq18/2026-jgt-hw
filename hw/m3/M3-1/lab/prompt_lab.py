# -*- coding: utf-8 -*-
"""提示评测：跑 N 次，算三个指标，出一张表。

    python prompt_lab.py --runs 5                 # 有 DS_API_KEY 时默认走 DeepSeek 真模型
    python prompt_lab.py --provider mock --runs 5 # 离线伪模型（对照、无网用）
    python prompt_lab.py --task nodata --runs 5   # 对照组：不把中间量给模型，看它怎么答

三个指标：
    一致率  关键字段在 N 次里完全相同的比例（抽取类任务应当 5/5）
    通过率  能通过 schema 校验的次数比（这一项不靠运气）
    偏差    数值字段的极差 max − min（不为 0 就说明这个数不该由它算）

DeepSeek 真模型（2026-12）：deepseek-flash，非思考模式，temperature=0，key 读 DS_API_KEY
（找不到会依次查 DEEPSEEK_API_KEY、_secrets/ds_key.txt，见 llm_client.py）。

mock 模式：一个确定性的「伪模型」，用哈希做种子，按固定分布产出答案，
           其中掺入真实的抖动（末位漂移）与真实的类型错（数字写成字符串）。
           它只用来验证流程与指标，不代表任何真实模型的能力。
"""
import argparse
import hashlib
import json
import os
import random
import sys

from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_client  # noqa: E402

SYS = """你是生态环境监测项目的空间数据分析助手。
约束：
1. 坐标一律带 CRS；
2. 任何面积、长度、计数必须调用工具，不得估算；
3. 信息不足时输出 "unknown"，不要推测；
4. 只输出 JSON，不要解释文字。"""

SCOPE = """任务：统计项目区内各汇水区的 NDVI 均值，并汇总全区。
范围：项目区 1 800 m 见方，EPSG:4548
时相：2026-11，Sentinel-2 L2A，20 m
输出字段：ndvi_mean, n_cells, nodata_n, crs, phase"""

# 给真模型用的同一道题：把「工具已经算好的中间量」摆出来，只留一步除法给它
USER = """任务：统计项目区内各汇水区的 NDVI 均值，并汇总全区。
范围：项目区 1 800 m 见方，EPSG:4548；时相：2026-11，Sentinel-2 L2A，20 m
工具已算好的中间量（直接用，不要重新取数、不要自己重算）：
- 有效像元数 n_cells = 7968
- NoData 像元数 nodata_n = 132
- 全部有效像元的 NDVI 之和 = 584.8512
输出字段：ndvi_mean, n_cells, nodata_n, crs, phase（只输出一个 JSON 对象）"""

# 对照组：只给题目、不给中间量
USER_NO_DATA = SCOPE

# 本机实算的真值：7 968 个有效像元，NoData 132 格，均值 0.0734（见 assets/token_budget.json）
TRUTH = {"ndvi_mean": 0.0734, "n_cells": 7968, "nodata_n": 132}


def call_mock(prompt, run, user=None):
    """伪模型：同一提示，结果基本一致但末位会漂；偶尔把数字写成字符串。"""
    seed = int(hashlib.sha256((prompt + str(run)).encode("utf-8")).hexdigest()[:8], 16)
    rnd = random.Random(seed)
    v = TRUTH["ndvi_mean"] + rnd.choice([-0.0003, 0.0, 0.0002, 0.0005])
    out = {
        "ndvi_mean": round(v, 4),
        "n_cells": TRUTH["n_cells"],
        "nodata_n": TRUTH["nodata_n"],
        "crs": "EPSG:4548",
        "phase": "2026-11",
    }
    if run == 3:                      # 第 3 次故意出类型错，用来演示「通过率」
        out["ndvi_mean"] = "%.4f" % v
    return json.dumps(out, ensure_ascii=False)


def call_deepseek(prompt, run, user=None, model=None):
    """真实模型（DeepSeek deepseek-flash）：非思考模式，temperature=0，仍然不保证逐位相同。"""
    r = llm_client.chat(
        [{"role": "system", "content": prompt},
         {"role": "user", "content": user or USER}],
        model=model, temperature=0, max_tokens=600, thinking=False)
    return r["content"]


def extract_json(txt):
    txt = txt.strip()
    if txt.startswith("```"):
        txt = txt.split("```")[1]
        txt = txt[txt.find("{"):]
    i, j = txt.find("{"), txt.rfind("}")
    return json.loads(txt[i:j + 1]) if i >= 0 and j > i else None


def pick_provider(asked):
    if asked == "auto":
        return "deepseek" if llm_client.has_key() else "mock"
    return asked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--provider", default="auto", choices=["auto", "deepseek", "mock"],
                    help="auto：有 DS_API_KEY 走 deepseek，否则退回 mock")
    ap.add_argument("--model", default=None, help="缺省 deepseek-flash")
    ap.add_argument("--task", default="data", choices=["data", "nodata"],
                    help="data：给中间量；nodata：只给题目（看模型怎么应对信息不足）")
    ap.add_argument("--prompt", default=None, help="prompt.md 路径；缺省用内置模板")
    ap.add_argument("--schema", default=os.path.join(HERE, "schema.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "report.md"))
    a = ap.parse_args()

    provider = pick_provider(a.provider)
    if a.provider == "auto" and provider == "mock":
        print("[提示] 没找到 DS_API_KEY，本次用 mock 伪模型；要用真模型请先设环境变量 DS_API_KEY。")

    prompt = SYS
    if a.prompt and os.path.exists(a.prompt):
        prompt = open(a.prompt, encoding="utf-8").read()
    user = USER if a.task == "data" else USER_NO_DATA

    schema = json.load(open(a.schema, encoding="utf-8"))
    v = Draft202012Validator(schema)
    if provider == "mock":
        call = lambda p, k: call_mock(p, k, user)
        model_name = "mock（教学伪模型）"
    else:
        model_name = a.model or llm_client.DEFAULT_MODEL
        call = lambda p, k: call_deepseek(p, k, user, a.model)

    rows, objs, pass_n = [], [], 0
    for k in range(1, a.runs + 1):
        try:
            raw = call(prompt, k)
        except Exception as e:
            rows.append((k, "调用失败：" + str(e)[:40], "-", "✗"))
            continue
        try:
            obj = extract_json(raw)
        except Exception as e:
            obj = None
            rows.append((k, "解析失败：" + str(e)[:26], "-", "✗"))
            continue
        errs = sorted(v.iter_errors(obj), key=lambda e: list(e.absolute_path))
        ok = not errs
        pass_n += ok
        msg = "通过" if ok else errs[0].message[:34]
        val = obj.get("ndvi_mean")
        rows.append((k, msg, val, "✓" if ok else "✗"))
        if ok:
            objs.append(obj)

    # 一致率：通过的几次里，关键字段是否完全相同
    keys = ["ndvi_mean", "n_cells", "nodata_n", "crs", "phase"]
    sig = {json.dumps({k: o.get(k) for k in keys}, sort_keys=True, ensure_ascii=False)
           for o in objs}
    same = (1.0 if len(sig) == 1 else 0.0) if objs else None

    nums = [o["ndvi_mean"] for o in objs if isinstance(o.get("ndvi_mean"), (int, float))]
    spread = (max(nums) - min(nums)) if len(nums) > 1 else 0.0

    print("=" * 58)
    print("提示评测　provider=%s　model=%s　task=%s　runs=%d"
          % (provider, model_name, a.task, a.runs))
    print("=" * 58)
    for k, msg, val, flag in rows:
        print("  第 %d 次  %s  ndvi_mean=%s  %s" % (k, flag, val, msg))
    print("-" * 58)
    if objs:
        print("  一致率 %.0f%%　（%d 次通过，出现 %d 种不同结果）"
              % (100.0 * same, len(objs), len(sig)))
    else:
        print("  一致率 —　（%d 次里没有一次通过）" % a.runs)
    print("  通过率 %.0f%%　（%d/%d）" % (100.0 * pass_n / a.runs, pass_n, a.runs))
    print("  偏  差 %.4f　（%s）" % (spread, "不该由它算" if spread > 0 else "稳定"))

    if provider == "mock":
        print("\n  注：mock 是教学用伪模型，只验证流程与指标，不代表真实模型能力。")
    elif a.task == "nodata":
        print("\n  注：只给题目不给数据时，真模型往往照着约束输出 unknown —— 它不是在应付，")
        print("      是在守「信息不足就输出 unknown」那条约束；对不上 schema 是题目缺料。")

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("# 提示评测报告\n\n")
        f.write("- 提供方：%s\n- 模型：%s\n- 任务：%s\n- 次数：%d\n- 提示：%s\n\n"
                % (provider, model_name, a.task, a.runs, a.prompt or "内置模板"))
        f.write("| 次 | 结果 | ndvi_mean |\n|---|---|---|\n")
        for k, msg, val, flag in rows:
            f.write("| %d | %s %s | %s |\n" % (k, flag, msg, val))
        f.write("\n- 一致率 %s\n- 通过率 %.0f%%\n- 偏差 %.4f\n"
                % (("%.0f%%" % (100.0 * same)) if objs else "—",
                   100.0 * pass_n / a.runs, spread))
        f.write("\n## 一句结论\n\n（自己填：这份提示在什么条件下稳、在什么条件下不稳。）\n")
    print("\n写出 %s" % a.out)


if __name__ == "__main__":
    sys.exit(main())

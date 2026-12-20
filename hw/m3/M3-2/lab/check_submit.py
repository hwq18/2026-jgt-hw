# -*- coding: utf-8 -*-
"""M3-2 验收脚本：读 trace.json 与 state.json，逐条检查四条验收。

用法：
    python check_submit.py trace.json state.json
    python check_submit.py trace.json state.json --fault   # 交的是 --fault 版本时加上
"""
import json
import sys


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def near(a, b, tol=0.05):
    try:
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fault = "--fault" in sys.argv
    if len(args) != 2:
        print("用法：python check_submit.py trace.json state.json [--fault]")
        sys.exit(2)
    try:
        tr, st = load(args[0]), load(args[1])
    except Exception as e:
        print("FAIL 读文件失败：%s" % e)
        sys.exit(1)

    results = []

    # 1 结构
    ok = isinstance(tr, dict) and isinstance(tr.get("trace"), list) and len(tr["trace"]) >= 6
    if ok:
        for t in tr["trace"]:
            if "thought" not in t or "prompt_tokens" not in t:
                ok = False
            if t.get("tool") and ("args" not in t or "ok" not in t):
                ok = False
        ok = ok and tr.get("model_calls") == sum(
            1 for t in tr["trace"]
            if t.get("kind") == "model" or (t.get("kind") is None and bool(t.get("thought"))))
    results.append(("结构：每一步都想/做/看齐全，调用次数对得上", ok))

    # 2 数值
    last = tr["trace"][-1] if tr.get("trace") else {}
    ans = last.get("answer") or {}
    ok = (ans.get("low_catchments") == ["W1", "W3"]
          and near(ans.get("total_area_ha"), 109.56)
          and ans.get("nearest_outfall", {}).get("W1", {}).get("oid") == "OF04"
          and near(ans.get("nearest_outfall", {}).get("W1", {}).get("dist_m"), 88.6)
          and ans.get("nearest_outfall", {}).get("W3", {}).get("oid") == "OF07"
          and near(ans.get("nearest_outfall", {}).get("W3", {}).get("dist_m"), 96.7))
    results.append(("结果：W1、W3；109.56 ha；OF04 88.6 m；OF07 96.7 m", ok))

    # 3 错误回填（若这次运行里出现过失败调用）
    fails = [i for i, t in enumerate(tr.get("trace", [])) if t.get("tool") and not t.get("ok")]
    ok = all(i + 1 < len(tr["trace"]) for i in fails)
    if fault:
        ok = ok and len(fails) == 1 and "is not of type 'number'" in (tr["trace"][fails[0]].get("error") or "")
    results.append(("错误回填：失败调用后有下一步%s" % ("，且看得到原话报错" if fault else ""), ok))

    # 4 终态状态表
    keys = set(st.keys()) if isinstance(st, dict) else set()
    ok = keys == {"low_cids", "total_area_ha", "outfalls"}
    if ok:
        ok = (st.get("low_cids") == ["W1", "W3"] and near(st.get("total_area_ha"), 109.56)
              and st.get("outfalls") == {"W1": "OF04", "W3": "OF07"})
        tail = [t for t in tr.get("trace", []) if t.get("state")]
        ok = ok and (not tail or tail[-1]["state"] == st)
    results.append(("终态：state 三个字段齐全、与 trace 一致、不夹带历史", ok))

    bad = 0
    for i, (name, ok) in enumerate(results, 1):
        print("%s %d. %s" % ("PASS" if ok else "FAIL", i, name))
        bad += 0 if ok else 1
    print("\n%d / %d 条通过" % (len(results) - bad, len(results)))
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()

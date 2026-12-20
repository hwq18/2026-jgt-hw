# -*- coding: utf-8 -*-
"""M3-2 随堂实验 starter：补全四处 TODO，让 Agent Loop 跑通。

默认用真实模型（DeepSeek deepseek-flash，先设环境变量 DS_API_KEY）跑一圈；
工具、schema 校验、循环骨架都给好了，你只补循环里的四件事。
跑通后与 ../agent_lab.py（参考实现）、../check_submit.py（验收）对照。

用法：
    python agent_loop.py                       # 真模型 ReAct（有 DS_API_KEY 时默认）
    python agent_loop.py --provider script     # 离线剧本模型（无 key / 无网时对照）
    python agent_loop.py --fault               # 注入一次参数类型错
    python agent_loop.py --compact             # 同时打印压缩前后的 token
"""
import argparse
import csv
import json
import math
import os
import sys

from jsonschema import Draft202012Validator

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")

    def ntok(text):
        return len(_ENC.encode(text))
except Exception:
    def ntok(text):
        return int(len(text) * 0.9)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
sys.path.insert(0, os.path.dirname(HERE))      # llm_client.py 在上一层 lab/
import llm_client  # noqa: E402

SYSTEM = ("你是「景感智图」空间分析助手。所有数值必须调用工具取得，严禁自己计算；"
          "回答只输出 JSON。")
MAX_STEPS = 12
TASK_LLM = ("找出项目区里 NDVI 均值低于 0.15 的汇水区，合计它们的面积（公顷），"
            "并给出每个片区最近的排口及距离（米）。最后输出 JSON。最终只输出一个 JSON 对象："
            "low_catchments（低于 0.15 的片区号数组）、total_area_ha（数字，公顷）、"
            "nearest_outfall（对象，键是片区号，值是 {\"oid\": 排口编号, \"dist_m\": 距离米数}）。")

TOOLS = [
    {"type": "function", "function": {
        "name": "list_catchments",
        "description": "列出项目区全部汇水区的编号、名称、面积（公顷）与 NDVI 均值。",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "filter_catchments",
        "description": "按字段阈值筛选汇水区，返回满足条件的片区编号列表。",
        "parameters": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": ["ndvi_mean", "area_ha"]},
                "op": {"type": "string", "enum": ["<", "<=", ">", ">="]},
                "threshold": {"type": "number", "description": "阈值，例如 0.15"}},
            "required": ["field", "op", "threshold"],
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "sum_area",
        "description": "汇总给定片区的面积，返回片区数与合计公顷数。",
        "parameters": {
            "type": "object",
            "properties": {
                "cids": {"type": "array", "items": {"type": "string", "pattern": "^W[1-6]$"},
                         "minItems": 1}},
            "required": ["cids"],
            "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "nearest_outfall",
        "description": "计算给定片区几何中心到最近排口的水平距离（米），返回排口编号、名称与距离。",
        "parameters": {
            "type": "object",
            "properties": {"cid": {"type": "string", "pattern": "^W[1-6]$"}},
            "required": ["cid"],
            "additionalProperties": False}}},
]
SPECS = {t["function"]["name"]: t["function"] for t in TOOLS}


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


CATCH = _load("catchments.csv")
OUTFALL = _load("outfalls.csv")
IDX = {r["cid"]: r for r in CATCH}


# ── 工具（给好了）：四个真函数，直接读 CSV ──
def _list_catchments():
    return [{"cid": r["cid"], "name": r["name"], "area_ha": float(r["area_ha"]),
             "ndvi_mean": float(r["ndvi_mean"])} for r in CATCH]


def _filter_catchments(field, op, threshold):
    cmp = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
           ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}[op]
    cids = [r["cid"] for r in CATCH if cmp(float(r[field]), float(threshold))]
    return {"field": field, "op": op, "threshold": threshold, "cids": cids}


def _sum_area(cids):
    total = 0.0
    for c in cids:
        if c not in IDX:
            raise ValueError("未知片区编号：%s" % c)
        total += float(IDX[c]["area_ha"])
    return {"n": len(cids), "total_ha": round(total, 2)}


def _nearest_outfall(cid):
    if cid not in IDX:
        raise ValueError("未知片区编号：%s" % cid)
    r = IDX[cid]
    x, y = float(r["cx"]), float(r["cv"])
    best = min(OUTFALL, key=lambda o: math.hypot(float(o["lon"]) - x, float(o["lat"]) - y))
    d = math.hypot(float(best["lon"]) - x, float(best["lat"]) - y)
    return {"cid": cid, "oid": best["oid"], "name": best["name"], "dist_m": round(d, 1)}


HANDLERS = {
    "list_catchments": _list_catchments,
    "filter_catchments": _filter_catchments,
    "sum_area": _sum_area,
    "nearest_outfall": _nearest_outfall,
}


def dispatch(name, args):
    """给好了：args 已经是字典；按 schema 校验后执行，错误也返回，不抛给调用方。"""
    spec = SPECS.get(name)
    if spec is None:
        return {"ok": False, "error": "unknown tool: %s" % name}
    errs = sorted(Draft202012Validator(spec["parameters"]).iter_errors(args),
                  key=lambda e: [str(p) for p in e.path])
    if errs:
        return {"ok": False, "error": errs[0].message}
    try:
        return {"ok": True, "result": HANDLERS[name](**args)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


# ── 剧本模型（给好了，--provider script 时用）：按 observation 决定下一步，不是真 LLM ──
def script_next(messages, fault=False):
    """返回 (thought, tool, args, answer)。tool 为 None 时 answer 有值。"""
    tools = [m for m in messages if m["role"] == "tool"]
    if not tools:
        return ("先看全貌：有哪些片区、NDVI 均值是多少", "list_catchments", {}, None)
    last, out = tools[-1], json.loads(tools[-1]["content"])
    if last["name"] == "list_catchments" and out["ok"]:
        had_err = any(m["name"] == "filter_catchments" and not json.loads(m["content"])["ok"]
                      for m in tools)
        thr = "0.15" if (fault and not had_err) else 0.15
        return ("拿到 6 个片区的 NDVI，筛出低于 0.15 的",
                "filter_catchments", {"field": "ndvi_mean", "op": "<", "threshold": thr}, None)
    if last["name"] == "filter_catchments":
        if not out["ok"]:
            return ("工具报类型错：threshold 是字符串不是数字，改成数字重试",
                    "filter_catchments", {"field": "ndvi_mean", "op": "<", "threshold": 0.15}, None)
        return ("低于 0.15 的是 " + "、".join(out["result"]["cids"]) + "，合计面积问工具",
                "sum_area", {"cids": out["result"]["cids"]}, None)
    if last["name"] == "sum_area" and out["ok"]:
        low = [json.loads(m["content"])["result"]["cids"] for m in tools
               if m["name"] == "filter_catchments" and json.loads(m["content"])["ok"]][-1]
        done = [json.loads(m["content"])["result"]["cid"] for m in tools
                if m["name"] == "nearest_outfall" and json.loads(m["content"])["ok"]]
        rest = [c for c in low if c not in done]
        if rest:
            return ("合计 %.2f 公顷。查 %s 的最近排口" % (out["result"]["total_ha"], rest[0]),
                    "nearest_outfall", {"cid": rest[0]}, None)
    if last["name"] == "nearest_outfall" and out["ok"]:
        low = [json.loads(m["content"])["result"]["cids"] for m in tools
               if m["name"] == "filter_catchments" and json.loads(m["content"])["ok"]][-1]
        done = [json.loads(m["content"])["result"] for m in tools
                if m["name"] == "nearest_outfall" and json.loads(m["content"])["ok"]]
        if len(done) == len(low):
            total = [json.loads(m["content"])["result"]["total_ha"] for m in tools
                     if m["name"] == "sum_area" and json.loads(m["content"])["ok"]][-1]
            ans = {"low_catchments": low, "total_area_ha": total,
                   "nearest_outfall": {d["cid"]: {"oid": d["oid"], "dist_m": d["dist_m"]}
                                       for d in done}}
            return ("信息齐了，按 schema 输出结论", None, None, ans)
        rest = [c for c in low if c not in [d["cid"] for d in done]]
        return ("再查 %s 的最近排口" % rest[0], "nearest_outfall", {"cid": rest[0]}, None)
    raise RuntimeError("剧本没有覆盖到的分支：%s" % last["content"][:80])


# ═══════════════ 你要补的四处 ═══════════════

def run_tool(name, arguments):
    """TODO 1（5 行）：arguments 是 JSON 字符串，解析成 dict 再交给 dispatch。

    解析失败别抛异常：返回 {"ok": False, "error": "arguments 不是合法 JSON：..."}，
    这样错误才能作为观察回填给模型。
    """
    try:
        args = json.loads(arguments)
        if not isinstance(args, dict):
            raise ValueError("arguments 必须是 JSON 对象")
        return dispatch(name, args)
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        return {"ok": False, "error": "arguments 不是合法 JSON: " + str(e)}


def apply_state(state, tool, result):
    """TODO 2（5 行）：工具成功后，把结果写进 state 表（就地改 state）。

    - filter_catchments → state["low_cids"] = result["cids"]
    - sum_area          → state["total_area_ha"] = result["total_ha"]
    - nearest_outfall   → state["outfalls"][result["cid"]] = result["oid"]
    """
    if tool == "filter_catchments":
        state["low_cids"] = result["cids"]

    elif tool == "sum_area":
        state["total_area_ha"] = result["total_ha"]

    elif tool == "nearest_outfall":
        state["outfalls"][result["cid"]] = result["oid"]


def guard_stop(step, tool, arguments, trace, max_steps):
    """TODO 3（4 行）：护栏。返回停下来的原因（字符串），不停返回 None。

    - step 到 max_steps → "max_steps reached"
    - 同工具、同 arguments 之前已经成功调过一次 → "重复调用：%s" % tool
    """
    if step >= max_steps:
        return "max_steps reached"

    try:
        current = json.dumps(
            json.loads(arguments),
            sort_keys=True,
            ensure_ascii=False
        )
    except (TypeError, json.JSONDecodeError):
        current = arguments

    for item in trace:
        if item.get("tool") == tool and item.get("ok"):
            try:
                previous = json.dumps(
                    json.loads(item.get("args", "")),
                    sort_keys=True,
                    ensure_ascii=False
                )
            except (TypeError, json.JSONDecodeError):
                previous = item.get("args")

            if previous == current:
                return "重复调用：%s" % tool

    return None


def compact_view(state, last_obs):
    """TODO 4（4 行）：压缩后的一屏——只含 system、state 表、最近一条观察。

    返回 {"system": SYSTEM, "state": state, "last_observation": last_obs}；
    主程序会量它的 token 数，与全量历史对比。
    """
    return {
    "system": SYSTEM,
    "state": state,
    "last_observation": last_obs
}


# ═══════════════ 循环（给好了，调用你的四个函数） ═══════════════

def prompt_tokens(messages):
    text = json.dumps({"system": SYSTEM, "tools": TOOLS, "messages": messages},
                      ensure_ascii=False, separators=(",", ":"))
    return ntok(text)


def _parse_answer(txt):
    """从模型最后一段话里抠出 JSON 对象；抠不出返回 None。"""
    if not txt:
        return None
    i, j = txt.find("{"), txt.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(txt[i:j + 1])
    except Exception:
        return None


def _is_model_entry(t):
    return t.get("kind") == "model" or (t.get("kind") is None and bool(t.get("thought")))


def run_loop_llm(fault=False, max_steps=MAX_STEPS, model=None, thinking=False):
    """真模型版主循环（DeepSeek）：你补的四个函数在下面被逐个调用。"""
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": TASK_LLM}]
    state = {"low_cids": None, "total_area_ha": None, "outfalls": {}}
    trace, last_prompt, last_obs = [], 0, None
    prompt_usage = []
    fault_pending = fault

    for step in range(1, max_steps + 1):
        r = llm_client.chat(messages, TOOLS, model=model, thinking=thinking)
        p_tok, c_tok = r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
        prompt_usage.append(p_tok)
        last_prompt = p_tok
        messages.append(llm_client.assistant_message(r))
        thought = r["content"] or ""

        if not r["tool_calls"]:
            ans = _parse_answer(thought)
            trace.append({"step": step, "kind": "model", "thought": thought,
                          "prompt_tokens": p_tok, "completion_tokens": c_tok,
                          "tool": None, "answer": ans})
            break

        trace.append({"step": step, "kind": "model", "thought": thought,
                      "prompt_tokens": p_tok, "completion_tokens": c_tok, "tool": None})
        stopped = False
        for tc in r["tool_calls"]:
            name, raw = tc["name"], tc["arguments"]
            if fault_pending and name == "filter_catchments":
                try:   # 故障注入：第一次把 threshold 改成字符串
                    a = json.loads(raw)
                    a["threshold"] = str(a["threshold"])
                    raw = json.dumps(a, ensure_ascii=False)
                    fault_pending = False
                except Exception:
                    pass
            out = run_tool(name, raw)                       # ← TODO 1
            obs = json.dumps(out, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
            last_obs = {"name": name, "ok": out["ok"], "result": out.get("result"),
                        "error": out.get("error")}
            if out["ok"]:
                apply_state(state, name, out["result"])     # ← TODO 2
            entry = {"step": step, "kind": "tool", "thought": "", "prompt_tokens": 0,
                     "tool": name, "args": raw, "ok": out["ok"],
                     "error": None if out["ok"] else out.get("error"),
                     "result": out.get("result"),
                     "state": json.loads(json.dumps(state))}
            trace.append(entry)
            why = guard_stop(step, name, raw, trace[:-1], max_steps)   # ← TODO 3
            if why:
                entry["stop"] = why
                stopped = True
                break
        if stopped:
            break

    return {"mode": "react", "provider": "llm", "model": model or llm_client.DEFAULT_MODEL,
            "fault": fault,
            "model_calls": sum(1 for t in trace if _is_model_entry(t)),
            "tool_calls": sum(1 for t in trace if t.get("tool")),
            "failed_calls": sum(1 for t in trace if t.get("tool") and not t.get("ok")),
            "prompt_tokens": prompt_usage,
            "total_input_tokens": sum(prompt_usage),
            "final_prompt_tokens": last_prompt,
            "state": state, "trace": trace, "last_obs": last_obs}


def run_loop_script(fault=False, max_steps=MAX_STEPS):
    """剧本版主循环（--provider script，无 key / 无网对照）：同一套四个函数，只是不问真模型。"""
    messages = [{"role": "system", "content": SYSTEM}]
    state = {"low_cids": None, "total_area_ha": None, "outfalls": {}}
    trace, last_prompt, last_obs = [], 0, None

    for step in range(1, max_steps + 1):
        last_prompt = prompt_tokens(messages)
        thought, tool, args, answer = script_next(messages, fault=fault)
        entry = {"step": step, "thought": thought, "prompt_tokens": last_prompt}

        if tool is None:
            entry["answer"] = answer
            trace.append(entry)
            messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
            break

        raw = json.dumps(args, ensure_ascii=False)
        messages.append({"role": "assistant", "content": thought,
                         "tool_call": {"name": tool, "arguments": raw}})
        out = run_tool(tool, raw)                           # ← TODO 1
        obs = json.dumps(out, ensure_ascii=False)
        messages.append({"role": "tool", "name": tool, "content": obs})
        last_obs = {"name": tool, "ok": out["ok"], "result": out.get("result"),
                    "error": out.get("error")}
        if out["ok"]:
            apply_state(state, tool, out["result"])         # ← TODO 2

        entry.update({"tool": tool, "args": raw, "ok": out["ok"],
                      "error": None if out["ok"] else out["error"],
                      "result": out.get("result"),
                      "state": json.loads(json.dumps(state))})
        trace.append(entry)

        why = guard_stop(step, tool, raw, trace[:-1], max_steps)    # ← TODO 3
        if why:
            entry["stop"] = why
            break

    return {"mode": "react", "provider": "script", "fault": fault,
            "model_calls": sum(1 for t in trace if _is_model_entry(t)),
            "tool_calls": sum(1 for t in trace if t.get("tool")),
            "failed_calls": sum(1 for t in trace if t.get("tool") and not t.get("ok")),
            "total_input_tokens": sum(t.get("prompt_tokens", 0) for t in trace),
            "final_prompt_tokens": last_prompt,
            "state": state, "trace": trace,
            "last_obs": last_obs}


def print_trace(res):
    head = "ReAct"
    if res.get("provider") == "llm":
        head += " ｜ %s" % res.get("model")
    print("%s ｜ 模型调用 %d 次 ｜ 工具调用 %d 次 ｜ 输入合计 %s token" %
          (head, res["model_calls"], res["tool_calls"], format(res["total_input_tokens"], ",")))
    for t in res["trace"]:
        if t.get("kind") == "tool":
            print("    做  %s(%s)" % (t["tool"], t["args"]))
            r = {"ok": t["ok"], "result": t.get("result"), "error": t.get("error")}
            print("    看  " + json.dumps(r, ensure_ascii=False)[:150])
            print("    态  %s" % json.dumps(t["state"], ensure_ascii=False))
            if t.get("stop"):
                print("    停  " + t["stop"])
            continue
        suffix = "，completion %s" % t["completion_tokens"] if t.get("completion_tokens") is not None else ""
        shown = t.get("thought") or ("（不发文字，直接发工具调用）" if t.get("kind") == "model" else "")
        print("[%d] 想  %s  (prompt %s token%s)" %
              (t["step"], shown, format(t.get("prompt_tokens", 0), ","), suffix))
        if t.get("tool"):
            print("    做  %s(%s)" % (t["tool"], t["args"]))
            r = {"ok": t["ok"], "result": t.get("result"), "error": t.get("error")}
            print("    看  " + json.dumps(r, ensure_ascii=False)[:150])
            print("    态  %s" % json.dumps(t["state"], ensure_ascii=False))
            if t.get("stop"):
                print("    停  " + t["stop"])
        elif "answer" in t:
            print("    答  " + json.dumps(t["answer"], ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["auto", "llm", "script"], default="auto",
                    help="auto：有 DS_API_KEY 走真模型，否则用离线剧本")
    ap.add_argument("--model", default=None)
    ap.add_argument("--fault", action="store_true")
    ap.add_argument("--compact", action="store_true")
    a = ap.parse_args()

    provider = ("llm" if llm_client.has_key() else "script") if a.provider == "auto" else a.provider
    if a.provider == "auto" and provider == "script":
        print("[提示] 没找到 DS_API_KEY，本次用离线剧本；真模型请先设环境变量 DS_API_KEY。", file=sys.stderr)

    res = (run_loop_llm(fault=a.fault, model=a.model) if provider == "llm"
           else run_loop_script(fault=a.fault))
    print_trace(res)

    print("\n终局 state：%s" % json.dumps(res["state"], ensure_ascii=False))
    if a.compact:
        view = compact_view(res["state"], res["last_obs"])       # ← TODO 4
        c = ntok(json.dumps(view, ensure_ascii=False, separators=(",", ":")))
        full = res["final_prompt_tokens"]
        print("压缩后一屏 %d token ｜ 全量 %d token ｜ 少 %d%%" %
              (c, full, round((1 - c / full) * 100)))

    with open("trace.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    with open("state.json", "w", encoding="utf-8") as f:
        json.dump(res["state"], f, ensure_ascii=False, indent=1)
    print("已写出 trace.json、state.json；接着跑：python ../check_submit.py trace.json state.json")

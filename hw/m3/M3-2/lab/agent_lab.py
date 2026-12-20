# -*- coding: utf-8 -*-
"""M3-2 随堂实验：最小 Agent Loop —— 剧本模型 + 真工具 + 真校验。

它不是「接了一个真大模型」，而是把 Agent Loop 的每一样零件都换成真的，
只把模型本身换成一段确定性的剧本（policy）：
  · 工具是真的：读 data/ 下的 CSV，面积、筛选、最近排口距离都是真算的
  · 校验是真的：jsonschema 用 tools 里的 parameters 校验，报错原文回填
  · 循环是真的：状态、重试、max_steps、终止条件都在这里
  · 模型是剧本：按 observation 决定下一步，只为把循环的每一步摆上桌面

用法：
    python agent_lab.py                        # ReAct，6 次模型调用
    python agent_lab.py --mode plan            # Plan-and-Execute，1 次规划调用
    python agent_lab.py --mode react --fault   # 注入一次参数类型错，看怎么爬出来
    python agent_lab.py --mode plan  --fault   # 看纯计划执行遇到错会怎样
    python agent_lab.py --compact              # 输出压缩后的上下文 token
    python agent_lab.py --json                 # 结构化 trace（供脚本读）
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
except Exception:  # 没装 tiktoken 时的粗略估算，仅影响显示
    def ntok(text):
        return int(len(text) * 0.9)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

SYSTEM = ("你是「景感智图」空间分析助手。所有数值必须调用工具取得，严禁自己计算；"
          "回答只输出 JSON。")
PLAN_SYSTEM = ("你是规划器。把任务拆成有序的工具步骤，只输出 JSON 数组；"
               "依赖前一步结果的参数写成 \"$步骤号.字段\"。")

MAX_STEPS = 12
TASK = ("找出项目区里 NDVI 均值低于 0.15 的汇水区，合计它们的面积（公顷），"
        "并给出每个片区最近的排口及距离（米）。最后输出 JSON。")

# 真模型版同一道题，多一句答案的字段约定（不然它自己发明键名，check_submit 对不上）
TASK_LLM = TASK + ("最终只输出一个 JSON 对象：low_catchments（低于 0.15 的片区号数组）、"
                   "total_area_ha（数字，公顷）、nearest_outfall（对象，键是片区号，"
                   "值是 {\"oid\": 排口编号, \"dist_m\": 距离米数}）。")


def _load(name):
    with open(os.path.join(DATA, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


CATCH = _load("catchments.csv")
OUTFALL = _load("outfalls.csv")
IDX = {r["cid"]: r for r in CATCH}

# ── 工具声明：真实 Function Calling 的形态（name / description / JSON Schema） ──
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


# ── 工具实现：全部是真算 ──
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
SPECS = {t["function"]["name"]: t["function"] for t in TOOLS}


def dispatch(name, arguments):
    """Agent 运行时的「行动」环节：解析 → 校验 → 执行 → 返回观察。"""
    spec = SPECS.get(name)
    if spec is None:
        return {"ok": False, "error": "unknown tool: %s" % name}
    if isinstance(arguments, str):
        try:
            args = json.loads(arguments)
        except json.JSONDecodeError as e:
            return {"ok": False, "error": "arguments 不是合法 JSON：%s" % e.msg}
    else:
        args = arguments
    errs = sorted(Draft202012Validator(spec["parameters"]).iter_errors(args),
                  key=lambda e: [str(p) for p in e.path])
    if errs:
        return {"ok": False, "error": errs[0].message}
    try:
        return {"ok": True, "result": HANDLERS[name](**args)}
    except Exception as e:  # 业务错误也要变成观察回填，不能让运行时崩掉
        return {"ok": False, "error": str(e)}


def prompt_text(messages, system=SYSTEM, tools=TOOLS):
    """模型这一次调用真正看到的东西（用于 token 计数）。"""
    return json.dumps({"system": system, "tools": tools, "messages": messages},
                      ensure_ascii=False, separators=(",", ":"))


# ───────────── ReAct：剧本模型（不是真 LLM） ─────────────
class ReactScript:
    """按 observation 决定下一步：想 → 做 → 看。只用来把循环跑起来。"""

    def __init__(self, fault=False):
        self.fault = fault

    def next(self, messages):
        tools = [m for m in messages if m["role"] == "tool"]
        if not tools:
            return ("先看全貌：有哪些片区、NDVI 均值是多少",
                    "list_catchments", {}, None)
        last, out = tools[-1], json.loads(tools[-1]["content"])
        if last["name"] == "list_catchments" and out["ok"]:
            had_err = any(m["name"] == "filter_catchments" and not json.loads(m["content"])["ok"]
                          for m in tools)
            thr = "0.15" if (self.fault and not had_err) else 0.15
            return ("拿到 6 个片区的 NDVI，筛出低于 0.15 的",
                    "filter_catchments", {"field": "ndvi_mean", "op": "<", "threshold": thr}, None)
        if last["name"] == "filter_catchments":
            if not out["ok"]:
                return ("工具报类型错：threshold 是字符串不是数字，改成数字重试",
                        "filter_catchments",
                        {"field": "ndvi_mean", "op": "<", "threshold": 0.15}, None)
            return ("低于 0.15 的是 " + "、".join(out["result"]["cids"]) + "，合计面积问工具",
                    "sum_area", {"cids": out["result"]["cids"]}, None)
        if last["name"] == "sum_area" and out["ok"]:
            low = [json.loads(m["content"])["result"]["cids"]
                   for m in tools if m["name"] == "filter_catchments"
                   and json.loads(m["content"])["ok"]][-1]
            done = [json.loads(m["content"])["result"]["cid"] for m in tools
                    if m["name"] == "nearest_outfall" and json.loads(m["content"])["ok"]]
            rest = [c for c in low if c not in done]
            if rest:
                return ("合计 %.2f 公顷。查 %s 的最近排口" % (out["result"]["total_ha"], rest[0]),
                        "nearest_outfall", {"cid": rest[0]}, None)
        if last["name"] == "nearest_outfall" and out["ok"]:
            low = [json.loads(m["content"])["result"]["cids"]
                   for m in tools if m["name"] == "filter_catchments"
                   and json.loads(m["content"])["ok"]][-1]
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


def run_react(fault=False, compact=False, max_steps=MAX_STEPS):
    script = ReactScript(fault=fault)
    messages = [{"role": "system", "content": SYSTEM}]
    trace, state = [], {"low_cids": None, "total_area_ha": None, "outfalls": {}}
    last_obs = None
    for step in range(1, max_steps + 1):
        p_tokens = ntok(prompt_text(messages))
        thought, tool, args, answer = script.next(messages)
        entry = {"step": step, "thought": thought, "prompt_tokens": p_tokens}
        if tool is None:
            entry.update({"tool": None, "args": None, "ok": True, "answer": answer})
            trace.append(entry)
            messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)})
            break
        raw = json.dumps(args, ensure_ascii=False)
        messages.append({"role": "assistant", "content": thought,
                         "tool_call": {"name": tool, "arguments": raw}})
        out = dispatch(tool, raw)
        obs = json.dumps(out, ensure_ascii=False)
        messages.append({"role": "tool", "name": tool, "content": obs})
        if out["ok"]:
            if tool == "filter_catchments":
                state["low_cids"] = out["result"]["cids"]
            elif tool == "sum_area":
                state["total_area_ha"] = out["result"]["total_ha"]
            elif tool == "nearest_outfall":
                state["outfalls"][out["result"]["cid"]] = out["result"]["oid"]
        entry.update({"tool": tool, "args": raw, "ok": out["ok"],
                      "error": None if out["ok"] else out["error"],
                      "result": out.get("result"),
                      "obs_tokens": ntok(obs),
                      "state": json.loads(json.dumps(state))})
        last_obs = {"name": tool, "ok": out["ok"], "result": out.get("result"),
                    "error": None if out["ok"] else out["error"]}
        trace.append(entry)
    else:
        trace.append({"step": max_steps, "tool": None, "ok": False,
                      "error": "max_steps reached"})
    summary = {
        "mode": "react", "fault": fault,
        "model_calls": sum(1 for t in trace if t.get("thought")),
        "tool_calls": sum(1 for t in trace if t.get("tool")),
        "failed_calls": sum(1 for t in trace if t.get("tool") and not t.get("ok")),
        "prompt_tokens": [t.get("prompt_tokens", 0) for t in trace],
        "total_input_tokens": sum(t.get("prompt_tokens", 0) for t in trace),
        "final_context_tokens": ntok(prompt_text(messages)),
        "state": state, "trace": trace,
    }
    if compact:
        summary["compact_context_tokens"] = ntok(
            json.dumps({"system": SYSTEM, "state": state, "last_observation": last_obs},
                       ensure_ascii=False, separators=(",", ":")))
    return summary


# ───────────── Plan-and-Execute：1 次规划，执行器按依赖跑 ─────────────
def make_plan(fault=False):
    return [
        {"tool": "filter_catchments",
         "args": {"field": "ndvi_mean", "op": "<", "threshold": "0.15" if fault else 0.15}},
        {"tool": "sum_area", "args": {"cids": "$1.cids"}},
        {"tool": "nearest_outfall", "foreach": "$1.cids", "args": {"cid": "$item"}},
    ]


def _resolve(value, results, item=None):
    if isinstance(value, dict):
        return {k: _resolve(v, results, item) for k, v in value.items()}
    if isinstance(value, list):
        return [_resolve(v, results, item) for v in value]
    if isinstance(value, str) and value.startswith("$"):
        ref = value[1:]
        if ref == "item":
            return item
        idx, _, field = ref.partition(".")
        if not field:
            return results[int(idx)]
        return results[int(idx)][field]
    return value


def run_plan(fault=False, replan=False, compact=False):
    plan_prompt = ntok(prompt_text([{"role": "user", "content": TASK}], PLAN_SYSTEM))
    plan = make_plan(fault=fault)
    plan_tokens = ntok(json.dumps(plan, ensure_ascii=False))
    results, trace = {}, []
    status = "done"
    for i, st in enumerate(plan, start=1):
        if "foreach" in st:
            items = _resolve(st["foreach"], results)
            rows = []
            for item in items:
                args = _resolve(st["args"], results, item)
                raw = json.dumps(args, ensure_ascii=False)
                out = dispatch(st["tool"], raw)
                trace.append({"step": len(trace) + 1, "tool": st["tool"], "args": raw,
                              "ok": out["ok"], "result": out.get("result"),
                              "error": None if out["ok"] else out["error"]})
                rows.append(out.get("result"))
                if not out["ok"]:
                    status = "failed"
                    break
            results[i] = rows
            if status == "failed":
                break
            continue
        args = _resolve(st["args"], results)
        raw = json.dumps(args, ensure_ascii=False)
        out = dispatch(st["tool"], raw)
        trace.append({"step": len(trace) + 1, "tool": st["tool"], "args": raw,
                      "ok": out["ok"], "result": out.get("result"),
                      "error": None if out["ok"] else out["error"]})
        if not out["ok"]:
            status = "failed"
            break
        results[i] = out["result"]

    answer = None
    if status == "done":
        low = results[1]["cids"]
        answer = {"low_catchments": low, "total_area_ha": results[2]["total_ha"],
                  "nearest_outfall": {r["cid"]: {"oid": r["oid"], "dist_m": r["dist_m"]}
                                      for r in results[3]}}
    summary = {
        "mode": "plan", "fault": fault, "replan": replan,
        "model_calls": 1, "planner_prompt_tokens": plan_prompt,
        "plan_tokens": plan_tokens, "total_input_tokens": plan_prompt,
        "executor_steps": len(trace),
        "tool_calls": len(trace),
        "failed_calls": sum(1 for t in trace if not t["ok"]),
        "status": status, "answer": answer, "trace": trace,
    }
    if status == "failed" and replan:
        summary["note"] = "纯 Plan-and-Execute 不走回头路：失败只能整份计划重来（再调 1 次规划模型）"
    if compact:
        summary["compact_context_tokens"] = ntok(
            json.dumps({"system": SYSTEM, "state": {"low_cids": results.get(1, {}).get("cids") if status == "done" else None}}, ensure_ascii=False))
    return summary


# ───────────── 真模型版（DeepSeek deepseek-flash）：同一套工具 / 校验 / 循环 ─────────────
def _extract_json(txt):
    if not txt:
        return None
    t = txt.strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except Exception:
        return None


def _extract_plan(txt):
    if not txt:
        return None
    t = txt.strip()
    i, j = t.find("["), t.rfind("]")
    if i < 0 or j <= i:
        return None
    try:
        arr = json.loads(t[i:j + 1])
    except Exception:
        return None
    if isinstance(arr, dict):
        arr = arr.get("plan")
    if not isinstance(arr, list) or not arr:
        return None
    for st in arr:
        if not isinstance(st, dict) or st.get("tool") not in HANDLERS:
            return None
        if not isinstance(st.get("args", {}), dict):
            return None
    return arr


def _apply_state(state, tool, result):
    if tool == "filter_catchments":
        state["low_cids"] = result["cids"]
    elif tool == "sum_area":
        state["total_area_ha"] = result["total_ha"]
    elif tool == "nearest_outfall":
        state["outfalls"][result["cid"]] = result["oid"]


def run_react_llm(fault=False, compact=False, max_steps=MAX_STEPS, model=None, thinking=False):
    """ReAct：模型换成真的 DeepSeek，工具、schema 校验、循环、护栏、计数都不变。"""
    import llm_client
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": TASK_LLM}]
    trace = []
    state = {"low_cids": None, "total_area_ha": None, "outfalls": {}}
    last_obs, seen = None, set()
    fault_pending = fault
    prompt_usage, completion_total = [], 0
    stop_reason = None

    for step in range(1, max_steps + 1):
        r = llm_client.chat(messages, TOOLS, model=model, thinking=thinking)
        p_tok, c_tok = r["usage"]["prompt_tokens"], r["usage"]["completion_tokens"]
        prompt_usage.append(p_tok)
        completion_total += c_tok
        thought = r["content"] or ""
        messages.append(llm_client.assistant_message(r))
        base = {"step": step, "kind": "model", "thought": thought, "prompt_tokens": p_tok,
                "completion_tokens": c_tok, "tool": None}

        if not r["tool_calls"]:
            ans = _extract_json(thought)
            entry = dict(base, ok=ans is not None, answer=ans)
            if ans is None:
                entry["raw"] = thought[:400]
            trace.append(entry)
            stop_reason = "answer" if ans is not None else "answer_not_json"
            break

        trace.append(dict(base, ok=True, tool_calls=[t["name"] for t in r["tool_calls"]]))
        for tc in r["tool_calls"]:
            name, raw = tc["name"], tc["arguments"]
            if fault_pending and name == "filter_catchments":
                try:   # 故障注入：第一次把 threshold 改成字符串，看它能不能看着报错改回来
                    a = json.loads(raw)
                    a["threshold"] = str(a["threshold"])
                    raw = json.dumps(a, ensure_ascii=False)
                    fault_pending = False
                except Exception:
                    pass
            if (name, raw) in seen:
                out = {"ok": False, "error": "护栏：同工具同参数已成功调用过，已拦截"}
            else:
                out = dispatch(name, raw)
                if out["ok"]:
                    seen.add((name, raw))
                    _apply_state(state, name, out["result"])
            obs = json.dumps(out, ensure_ascii=False)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": obs})
            last_obs = {"name": name, "ok": out["ok"], "result": out.get("result"),
                        "error": None if out["ok"] else out.get("error")}
            trace.append({"step": step, "kind": "tool", "thought": "", "prompt_tokens": 0,
                          "tool": name, "args": raw, "ok": out["ok"],
                          "error": None if out["ok"] else out["error"],
                          "result": out.get("result"), "obs_tokens": ntok(obs),
                          "state": json.loads(json.dumps(state))})
    else:
        trace.append({"step": max_steps, "kind": "model", "thought": "", "prompt_tokens": 0,
                      "tool": None, "ok": False, "raw": "max_steps reached"})
        stop_reason = "max_steps reached"

    summary = {
        "provider": "llm", "model": model or llm_client.DEFAULT_MODEL, "thinking": thinking,
        "mode": "react", "fault": fault, "stop_reason": stop_reason,
        "model_calls": sum(1 for t in trace if t.get("kind") == "model"),
        "tool_calls": sum(1 for t in trace if t.get("kind") == "tool"),
        "failed_calls": sum(1 for t in trace if t.get("kind") == "tool" and not t.get("ok")),
        "prompt_tokens": prompt_usage,
        "total_input_tokens": sum(prompt_usage),
        "total_completion_tokens": completion_total,
        "final_context_tokens": ntok(prompt_text(messages)),
        "state": state, "trace": trace,
    }
    if compact:
        summary["compact_context_tokens"] = ntok(
            json.dumps({"system": SYSTEM, "state": state, "last_observation": last_obs},
                       ensure_ascii=False, separators=(",", ":")))
    return summary


PLAN_TOOL_NOTES = (
    "工具与返回字段（返回字段写 \"$步骤号.字段\" 时才用得上）：\n"
    "- list_catchments() → 数组，元素 {cid, name, area_ha, ndvi_mean}\n"
    "- filter_catchments(field, op, threshold) → {cids: [...]}，cids 是片区号数组\n"
    "- sum_area(cids) → {n, total_ha}\n"
    "- nearest_outfall(cid) → {cid, oid, name, dist_m}\n"
)

PLAN_USER_LLM = (TASK + "\n\n" + PLAN_TOOL_NOTES +
                 "\n只输出一个 JSON 数组作为计划，每个元素形如 {\"tool\": 工具名, \"args\": {...}}。"
                 "args 里引用前面步骤的返回就写 \"$步骤号.字段\"（步骤号从 1 起，如 \"$1.cids\"）；"
                 "某一步要对数组逐项执行就加 \"foreach\": \"$步骤号.数组字段\"，args 里用 \"$item\" 取当前元素。"
                 "计划只排查数步骤，不要自己写答案，不要输出解释文字。")


def _exec_plan(plan, fault=False):
    """按计划跑工具；返回 (ok, results, trace, err)。与剧本版共用 _resolve / dispatch。"""
    results, trace, err, ok = {}, [], None, True
    fault_pending = fault
    for i, st in enumerate(plan, start=1):
        tool = st["tool"]
        if "foreach" in st:
            try:
                items = _resolve(st["foreach"], results)
            except Exception as e:
                ok, err = False, "foreach 解析失败：%s" % e
                trace.append({"step": len(trace) + 1, "tool": tool, "args": None,
                              "ok": False, "result": None, "error": err})
                break
            rows = []
            for item in items if isinstance(items, list) else []:
                try:
                    args = _resolve(st.get("args") or {}, results, item)
                except Exception as e:
                    ok, err = False, "参数解析失败：%s" % e
                    trace.append({"step": len(trace) + 1, "tool": tool, "args": None,
                                  "ok": False, "result": None, "error": err})
                    break
                raw = json.dumps(args, ensure_ascii=False)
                out = dispatch(tool, raw)
                trace.append({"step": len(trace) + 1, "tool": tool, "args": raw,
                              "ok": out["ok"], "result": out.get("result"),
                              "error": None if out["ok"] else out["error"]})
                if not out["ok"]:
                    ok, err = False, out.get("error")
                    break
                rows.append(out["result"])
            if not ok:
                break
            results[i] = rows
            continue
        try:
            args = _resolve(st.get("args") or {}, results)
        except Exception as e:
            ok, err = False, "参数解析失败：%s" % e
            trace.append({"step": len(trace) + 1, "tool": tool, "args": None,
                          "ok": False, "result": None, "error": err})
            break
        raw = json.dumps(args, ensure_ascii=False)
        if fault_pending and tool == "filter_catchments":
            try:
                a = dict(args)
                a["threshold"] = str(a["threshold"])
                raw = json.dumps(a, ensure_ascii=False)
                fault_pending = False
            except Exception:
                pass
        out = dispatch(tool, raw)
        trace.append({"step": len(trace) + 1, "tool": tool, "args": raw,
                      "ok": out["ok"], "result": out.get("result"),
                      "error": None if out["ok"] else out["error"]})
        if not out["ok"]:
            ok, err = False, out.get("error")
            break
        results[i] = out["result"]
    return ok, results, trace, err


def _answer_from_results(results):
    low, total, outfalls = None, None, {}
    for v in results.values():
        for it in (v if isinstance(v, list) else [v]):
            if not isinstance(it, dict):
                continue
            if "cids" in it and low is None:
                low = it["cids"]
            if "total_ha" in it:
                total = it["total_ha"]
            if it.get("oid") and it.get("cid"):
                outfalls[it["cid"]] = {"oid": it["oid"], "dist_m": it["dist_m"]}
    if low is None or total is None or not outfalls:
        return None
    return {"low_catchments": low, "total_area_ha": total, "nearest_outfall": outfalls}


def run_plan_llm(fault=False, replan=False, compact=False, model=None, thinking=False):
    """Plan-and-Execute：规划 1 次真模型调用，执行器按 $n.field / foreach 跑；失败可 --replan 再规划一次。"""
    import llm_client
    model_name = model or llm_client.DEFAULT_MODEL
    messages = [{"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": PLAN_USER_LLM}]
    prompt_usage, completion_total = [], 0
    r = llm_client.chat(messages, None, model=model, thinking=thinking, max_tokens=1200)
    prompt_usage.append(r["usage"]["prompt_tokens"])
    completion_total += r["usage"]["completion_tokens"]
    plan_raw = r["content"] or ""
    plan = _extract_plan(plan_raw)
    trace, results, status, answer, note = [], {}, "plan_parse_failed", None, None

    if plan is None:
        note = "规划输出不是合法 JSON 数组（前 200 字：%s）" % plan_raw[:200].replace("\n", " ")
    else:
        ok, results, trace, err = _exec_plan(plan, fault=fault)
        status = "done" if ok else "failed"
        if ok:
            answer = _answer_from_results(results)
        elif replan:
            messages.append({"role": "assistant", "content": plan_raw})
            messages.append({"role": "user",
                             "content": "执行到第 %d 步失败：%s。请修正计划，只输出新的 JSON 数组。" % (len(trace), err)})
            r2 = llm_client.chat(messages, None, model=model, thinking=thinking, max_tokens=1200)
            prompt_usage.append(r2["usage"]["prompt_tokens"])
            completion_total += r2["usage"]["completion_tokens"]
            plan2 = _extract_plan(r2["content"] or "")
            if plan2 is None:
                note = "重规划输出仍不是合法 JSON 数组"
            else:
                plan = plan2
                ok2, results2, trace2, err2 = _exec_plan(plan2, fault=False)
                for t in trace2:          # 接着编号，不重从 1 开始
                    t["step"] += len(trace)
                trace = trace + trace2
                results = results2
                status = "done" if ok2 else "failed"
                if ok2:
                    answer = _answer_from_results(results)
                else:
                    note = "重规划后仍失败：%s" % err2
        else:
            note = "纯 Plan-and-Execute 不走回头路：失败只能整份计划重来（加 --replan 再调 1 次规划模型）"

    summary = {
        "provider": "llm", "model": model_name, "thinking": thinking,
        "mode": "plan", "fault": fault, "replan": replan,
        "model_calls": len(prompt_usage),
        "planner_prompt_tokens": prompt_usage[0],
        "plan_tokens": ntok(json.dumps(plan, ensure_ascii=False)),
        "total_input_tokens": sum(prompt_usage),
        "total_completion_tokens": completion_total,
        "executor_steps": len(trace),
        "tool_calls": len(trace),
        "failed_calls": sum(1 for t in trace if not t["ok"]),
        "status": status, "answer": answer, "plan": plan, "trace": trace,
    }
    if note:
        summary["note"] = note
    if compact:
        s1 = results.get(1)
        summary["compact_context_tokens"] = ntok(json.dumps(
            {"system": SYSTEM, "state": {"low_cids": s1.get("cids") if isinstance(s1, dict) else None}},
            ensure_ascii=False))
    return summary


def brief(result):
    """把 observation 压成一行，屏幕上看得清。"""
    if "error" in result and result.get("error"):
        return "✗ " + result["error"]
    s = json.dumps(result.get("result") or result.get("answer"), ensure_ascii=False)
    return "✓ " + (s if len(s) <= 96 else s[:93] + "...")


def _react_head(r):
    head = "ReAct"
    if r.get("provider") == "llm":
        head += " ｜ %s ｜ 思考模式%s" % (r.get("model"), "开" if r.get("thinking") else "关")
    return head


def _print_tool_lines(t):
    print("    做  %s(%s)" % (t["tool"], t["args"]))
    print("    看  " + brief({"ok": t["ok"], "result": t.get("result"), "error": t.get("error")}))
    st = t.get("state") or {}
    if st:
        print("    态  low=%s total=%s outfalls=%s" %
              (st.get("low_cids"), st.get("total_area_ha"), st.get("outfalls")))


def print_react(r):
    print("%s ｜ 模型调用 %d 次 ｜ 工具调用 %d 次 ｜ 输入合计 %s token" %
          (_react_head(r), r["model_calls"], r["tool_calls"], format(r["total_input_tokens"], ",")))
    for t in r["trace"]:
        if t.get("kind") == "tool":
            _print_tool_lines(t)
            continue
        suffix = ""
        if t.get("completion_tokens") is not None:
            suffix = "，completion %s" % t["completion_tokens"]
        if t.get("kind") == "model" and t.get("tool_calls") and not t.get("thought"):
            shown = "（不发文字，直接发工具调用：%s）" % "、".join(t["tool_calls"])
        else:
            shown = t.get("thought", "")
        if shown or not t.get("tool"):
            print("[%d] 想  %s   (prompt %s token%s)" %
                  (t["step"], shown, format(t.get("prompt_tokens", 0), ","), suffix))
        if t.get("tool"):
            _print_tool_lines(t)
        elif t.get("answer") is not None:
            print("    答  " + json.dumps(t["answer"], ensure_ascii=False))
        elif t.get("raw"):
            print("    答  [不是 JSON] " + t["raw"][:200])


def print_plan(r):
    head = "Plan-and-Execute"
    if r.get("provider") == "llm":
        head += " ｜ %s ｜ 思考模式%s" % (r.get("model"), "开" if r.get("thinking") else "关")
    print("%s ｜ 规划调用 %d 次 ｜ 执行步 %d ｜ 输入合计 %s token ｜ %s" %
          (head, r["model_calls"], r["executor_steps"], format(r["total_input_tokens"], ","), r["status"]))
    print("计划（一次规划，之后不再问模型）：")
    plan = r.get("plan") if r.get("plan") is not None else make_plan(r["fault"])
    for st in plan:
        print("    %s(%s)%s" % (st["tool"], json.dumps(st.get("args", {}), ensure_ascii=False),
                              ("  foreach " + st["foreach"]) if "foreach" in st else ""))
    for t in r["trace"]:
        print("  执行 %d  %s(%s)  %s" % (t["step"], t["tool"], t["args"],
                                       brief({"ok": t["ok"], "result": t.get("result"), "error": t.get("error")})))
    if r.get("answer"):
        print("  结论  " + json.dumps(r["answer"], ensure_ascii=False))
    elif r.get("note"):
        print("  " + r["note"])


if __name__ == "__main__":
    import llm_client
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["react", "plan"], default="react")
    ap.add_argument("--provider", choices=["auto", "llm", "script"], default="auto",
                    help="auto：有 DS_API_KEY 走 DeepSeek 真模型，否则用剧本模型")
    ap.add_argument("--model", default=None, help="缺省 deepseek-flash")
    ap.add_argument("--thinking", action="store_true", help="开思考模式（默认关）")
    ap.add_argument("--fault", action="store_true")
    ap.add_argument("--replan", action="store_true", help="plan 模式失败后再规划一次（仅真模型）")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    provider = ("llm" if llm_client.has_key() else "script") if a.provider == "auto" else a.provider
    if a.provider == "auto" and provider == "script":
        print("[提示] 没找到 DS_API_KEY，本次用剧本模型；真模型请先设环境变量 DS_API_KEY。", file=sys.stderr)
    if a.mode == "react":
        res = (run_react_llm(fault=a.fault, compact=a.compact, model=a.model, thinking=a.thinking)
               if provider == "llm" else run_react(fault=a.fault, compact=a.compact))
    else:
        res = (run_plan_llm(fault=a.fault, replan=a.replan, compact=a.compact, model=a.model, thinking=a.thinking)
               if provider == "llm" else run_plan(fault=a.fault, replan=a.replan, compact=a.compact))
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1))
    elif a.mode == "react":
        print_react(res)
    else:
        print_plan(res)

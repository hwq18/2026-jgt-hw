# -*- coding: utf-8 -*-
"""DeepSeek API 客户端（OpenAI 兼容格式）——纯标准库 urllib，不需要装 openai 包。

端点与模型（2026-12 官方文档 api-docs.deepseek.com/zh-cn）：
    base_url  https://api.deepseek.com        模型  deepseek-flash（默认）/ deepseek-v4-pro
    思考模式默认是开的；本客户端默认显式关闭（thinking=disabled），需要时传 thinking=True。
    关闭后 temperature 等采样参数有效；开启后 temperature 被忽略、响应多出 reasoning_content，
    且请求带 tools 时，后续每一轮都要把历史 reasoning_content 原样回传，否则 400。

Key 读取顺序（第一个非空的生效；本模块任何情况下都不会打印 key）：
    1. 环境变量 DS_API_KEY
    2. 环境变量 DEEPSEEK_API_KEY
    3. 环境变量 DS_KEY_FILE 指向的文件
    4. 脚本所在目录往上 1~4 级的 _secrets/ds_key.txt（教师本机用）

用法：
    from llm_client import chat
    r = chat([{"role": "user", "content": "只回复：收到"}])
    print(r["content"], r["usage"])

    # 循环里反复调用，且希望「跑一次、以后回放」：
    from llm_client import Chat
    c = Chat(mode="auto", cache_dir="cache")    # mode: "api"（总是真调并录制）| "replay"（只读缓存）| "auto"
    r = c(messages, tools=TOOLS)
"""
import hashlib
import json
import os
import time
import urllib.error
import urllib.request

BASE_URL = os.environ.get("DS_BASE_URL", "https://api.deepseek.com").rstrip("/")
DEFAULT_MODEL = os.environ.get("DS_MODEL", "deepseek-flash")

# 这些状态码值得重试；4xx 里的 400/401/402/422 直接报错，重试没用
_RETRY_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    def __init__(self, status, message):
        super().__init__("DeepSeek API %s: %s" % (status, message))
        self.status = status
        self.message = message


def _read_key_file(path):
    try:
        txt = open(path, encoding="utf-8-sig").read().strip()
    except OSError:
        return ""
    if txt.lower().startswith(("ds_api_key=", "deepseek_api_key=")):
        txt = txt.split("=", 1)[1].strip()
    return txt.strip().strip('"').strip("'")


def find_key():
    """返回 (key, 来源说明)。找不到抛 RuntimeError。"""
    for name in ("DS_API_KEY", "DEEPSEEK_API_KEY"):
        v = os.environ.get(name, "").strip()
        if v:
            return v, "环境变量 " + name
    cands = []
    if os.environ.get("DS_KEY_FILE"):
        cands.append(os.environ["DS_KEY_FILE"])
    d = os.path.dirname(os.path.abspath(__file__))
    for _ in range(4):
        cands.append(os.path.join(d, "_secrets", "ds_key.txt"))
        d = os.path.dirname(d)
    for p in cands:
        v = _read_key_file(p)
        if v:
            return v, "文件 " + p
    raise RuntimeError(
        "没有找到 DeepSeek API Key：请设置环境变量 DS_API_KEY，"
        "或把 key 单独一行写入 _secrets/ds_key.txt"
    )


def has_key():
    try:
        find_key()
        return True
    except RuntimeError:
        return False


def chat(messages, tools=None, *, model=None, thinking=False, reasoning_effort=None,
         temperature=None, max_tokens=None, response_format=None,
         timeout=120, max_retries=3, api_key=None):
    """调一次 /chat/completions，返回规整后的 dict：

    content / reasoning_content / tool_calls[{id,name,arguments}] / finish_reason /
    usage{prompt_tokens, completion_tokens, total_tokens, cache_hit, cache_miss, reasoning_tokens} /
    latency_s / model
    """
    key = api_key or find_key()[0]
    body = {"model": model or DEFAULT_MODEL, "messages": messages, "stream": False,
            "thinking": {"type": "enabled" if thinking else "disabled"}}
    if thinking and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if temperature is not None and not thinking:
        body["temperature"] = temperature
    if max_tokens:
        body["max_tokens"] = max_tokens
    if tools:
        body["tools"] = tools
    if response_format:
        body["response_format"] = response_format

    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    url = BASE_URL + "/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json",
               "Authorization": "Bearer " + key, "User-Agent": "jinggan-zhitu-lab/1.0"}

    last = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            latency = time.time() - t0
            break
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8", "replace")
                msg = json.loads(detail).get("error", {}).get("message") or detail
            except Exception:
                msg = detail or str(e)
            msg = str(msg).replace(key, "sk-***")[:300]
            last = LLMError(e.code, msg)
            if e.code not in _RETRY_STATUS or attempt == max_retries:
                raise last
            wait = float(e.headers.get("Retry-After") or 0) or (2 ** (attempt + 1))
            time.sleep(min(wait, 20))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = LLMError(0, "网络错误：%s" % str(e).replace(key, "sk-***")[:200])
            if attempt == max_retries:
                raise last
            time.sleep(2 ** (attempt + 1))
    else:  # pragma: no cover
        raise last

    data = json.loads(raw)
    ch = (data.get("choices") or [{}])[0]
    m = ch.get("message") or {}
    tcs = []
    for tc in (m.get("tool_calls") or []):
        fn = tc.get("function") or {}
        tcs.append({"id": tc.get("id"), "name": fn.get("name"), "arguments": fn.get("arguments") or ""})
    u = data.get("usage") or {}
    det = u.get("completion_tokens_details") or {}
    usage = {
        "prompt_tokens": u.get("prompt_tokens", 0),
        "completion_tokens": u.get("completion_tokens", 0),
        "total_tokens": u.get("total_tokens", 0),
        "cache_hit": u.get("prompt_cache_hit_tokens"),
        "cache_miss": u.get("prompt_cache_miss_tokens"),
        "reasoning_tokens": det.get("reasoning_tokens"),
    }
    return {
        "content": m.get("content") or "",
        "reasoning_content": m.get("reasoning_content"),
        "tool_calls": tcs,
        "finish_reason": ch.get("finish_reason"),
        "usage": usage,
        "latency_s": round(latency, 2),
        "model": data.get("model") or body["model"],
    }


def assistant_message(r):
    """把 chat() 的返回拼成可回填进 messages 的 assistant 消息（含 reasoning_content）。"""
    m = {"role": "assistant", "content": r.get("content") or ""}
    if r.get("reasoning_content"):
        m["reasoning_content"] = r["reasoning_content"]
    if r.get("tool_calls"):
        m["tool_calls"] = [
            {"id": t["id"], "type": "function",
             "function": {"name": t["name"], "arguments": t["arguments"]}}
            for t in r["tool_calls"]
        ]
    return m


def _cache_key(messages, tools, opts):
    blob = json.dumps({"messages": messages, "tools": tools or None, **opts},
                      ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


class Chat:
    """带「录制 / 回放」的 chat 包装。

    mode="api"    : 总是真调 API，并把响应写进 cache_dir/<hash>.json
    mode="replay" : 只读缓存；未命中抛 RuntimeError（课堂无网、限时用）
    mode="auto"   : 命中读缓存，未命中真调并录制（默认）
    """

    def __init__(self, mode="auto", cache_dir=None, **defaults):
        if mode not in ("api", "replay", "auto"):
            raise ValueError("mode 只能是 api / replay / auto")
        self.mode = mode
        self.cache_dir = cache_dir
        self.defaults = defaults
        self.hits = 0
        self.calls = 0

    def _opts(self, kw):
        o = dict(self.defaults)
        o.update(kw)
        return {k: o.get(k) for k in ("model", "thinking", "reasoning_effort",
                                      "temperature", "max_tokens", "response_format")}

    def path_for(self, messages, tools, opts):
        o = dict(opts)
        o["model"] = o.get("model") or DEFAULT_MODEL
        o["thinking"] = bool(o.get("thinking"))
        return os.path.join(self.cache_dir, _cache_key(messages, tools, o) + ".json")

    def __call__(self, messages, tools=None, **kw):
        opts = self._opts(kw)
        p = self.path_for(messages, tools, opts)
        if self.mode in ("auto", "replay") and self.cache_dir and os.path.exists(p):
            self.hits += 1
            r = json.load(open(p, encoding="utf-8"))["response"]
            r["latency_s"] = 0.0
            r["replayed"] = True
            return r
        if self.mode == "replay":
            raise RuntimeError("回放缓存未命中：%s\n先在有网、有 key 的机器上跑一遍（mode=auto 或 api）生成缓存。" % p)
        self.calls += 1
        r = chat(messages, tools, **opts)
        if self.cache_dir:
            os.makedirs(self.cache_dir, exist_ok=True)
            with open(p, "w", encoding="utf-8") as f:
                json.dump({"request": {"opts": {k: v for k, v in opts.items() if k != "response_format"},
                                       "messages": messages, "tools": tools},
                           "response": r}, f, ensure_ascii=False, indent=1)
        return r


if __name__ == "__main__":
    key, src = find_key()
    print("key 来源：%s（长度 %d，已隐藏）" % (src, len(key)))
    r = chat([{"role": "user", "content": "只回复两个字：收到"}], max_tokens=16)
    print("content:", r["content"])
    print("usage:", r["usage"], "latency:", r["latency_s"], "model:", r["model"])

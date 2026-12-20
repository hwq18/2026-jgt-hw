# -*- coding: utf-8 -*-
"""把模型输出按 schema 校验 —— 让「格式」变成机器能查的东西。

用法：
  python check_schema.py out.json          # 校验一个文件
  python check_schema.py                   # 跑内置的四个典型错例
"""
import json
import os
import sys

from jsonschema import Draft202012Validator

HERE = os.path.dirname(os.path.abspath(__file__))

# 四个典型不合格输出：都不是瞎编的语气问题，而是「格式上过不了机器」的问题
SAMPLES = [
    ("A 数字写成了字符串",
     '{"ndvi_mean": "0.073", "n_cells": 893, "nodata_n": 12, "crs": "EPSG:4548", "phase": "2026-11"}'),
    ("B 漏了必填字段",
     '{"ndvi_mean": 0.073, "n_cells": 893, "nodata_n": 12, "phase": "2026-11"}'),
    ("C 把比例写成了百分数",
     '{"ndvi_mean": 7.3, "n_cells": 893, "nodata_n": 12, "crs": "EPSG:4548", "phase": "2026-11"}'),
    ("D 投影写成俗名、时相写成中文",
     '{"ndvi_mean": 0.073, "n_cells": 893, "nodata_n": 12, "crs": "WGS84", "phase": "2026年11月"}'),
]


def check(obj, validator, tag):
    errs = sorted(validator.iter_errors(obj), key=lambda e: list(e.absolute_path))
    if not errs:
        print("  [通过] %s" % tag)
        return True
    print("  [不通过] %s　%d 处" % (tag, len(errs)))
    for e in errs:
        path = "/".join(str(p) for p in e.absolute_path) or "(根)"
        print("      %-10s %s" % (path, e.message))
    return False


def main():
    schema = json.load(open(os.path.join(HERE, "schema.json"), encoding="utf-8"))
    v = Draft202012Validator(schema)

    if len(sys.argv) > 1:
        obj = json.load(open(sys.argv[1], encoding="utf-8"))
        ok = check(obj, v, sys.argv[1])
        sys.exit(0 if ok else 1)

    print("schema：%d 个必填字段，additionalProperties=false"
          % len(schema["required"]))
    n_ok = 0
    for tag, txt in SAMPLES:
        n_ok += check(json.loads(txt), v, tag)
    print("\n通过 %d / %d —— 四条都「读起来没问题」，机器一条都不放过"
          % (n_ok, len(SAMPLES)))


if __name__ == "__main__":
    main()

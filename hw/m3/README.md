# hw/m3 作业说明（M3-1 + M3-2）

学号：2510908107　姓名：杨亚秋

## 目录

- `M3-1/lab/`：提示与 schema 评测
  - `schema.json`：5 个必填字段 + `method`，`additionalProperties: false`
  - `prompt.md`：我写的 system 提示（角色、任务、6 条约束、最后一行是输出格式）
  - `report.md`：`python prompt_lab.py --runs 5 --prompt prompt.md` 的结果表 + 一句结论 + 修改意见
- `M3-2/lab/`：Agent Loop
  - `starter/agent_loop.py`：补完四处 TODO（`run_tool` / `apply_state` / `guard_stop` / `compact_view`）
  - `starter/trace.json`、`starter/state.json`：`python agent_loop.py` 跑出来的结果
  - `提交模板/结论.md`：实验结论

## 运行记录（deepseek-flash，非思考模式）

M3-1：

```
cd M3-1/lab
python prompt_lab.py --runs 5 --prompt prompt.md
python check_schema.py
```

结果：5/5 通过 schema，一致率 100%，偏差 0.0000。

M3-2：

```
cd M3-2/lab/starter
python agent_loop.py                                    → 3 次模型调用 / 4 次工具 / 2,595 token
python ../check_submit.py trace.json state.json         → 4/4 PASS
python agent_loop.py --fault                            → 4 次模型调用 / 5 次工具 / 3,614 token
python ../check_submit.py trace.json state.json --fault → 4/4 PASS
python agent_loop.py --compact                          → 1,066 → 134 token（少 87%），state 表 35 token
```

对照（参考实现 Plan-and-Execute）：

```
cd M3-2/lab
python agent_lab.py --mode plan                     → 1 次规划 286 token
python agent_lab.py --mode plan --fault             → 第 1 步失败停摆
python agent_lab.py --mode plan --fault --replan    → 2 次规划共 712 token，7 步跑完
```

运行前需设好环境变量 `DS_API_KEY`（key 只放环境变量，不写进文件）。

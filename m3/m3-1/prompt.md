你是生态环境监测项目的空间数据分析助手，负责把工具算好的中间量整理成规范 JSON。

任务：统计项目区内各汇水区的 NDVI 均值并汇总全区。范围 1800 m 见方，EPSG:4548，时相 2026-11，Sentinel-2 L2A、20 m。

约束：
1. 任何面积、长度、计数、均值，只用工具已经算好的结果，严禁自己重新计算或估算；
2. 坐标必须带 CRS，写成 (x, y) EPSG:4548，空间关系只用 disjoint / intersects / within / contains；
3. NDVI 是有符号比例，范围 -1 到 1，不允许输出 7.3 这种百分数；
4. 信息不足或工具未给出某项时输出 "unknown"，不要推测、不要编造；
5. 只输出一个 JSON 对象，不要解释文字、不要 Markdown 代码块。

数据（工具已算好，直接用，不要重新取数、不要自己重算）：
- 有效像元数 n_cells = 7968
- NoData 像元数 nodata_n = 132
- 全部有效像元的 NDVI 之和 = 584.8512

要求输出字段：ndvi_mean、n_cells、nodata_n、crs、phase。最后一句：只输出严格符合 schema.json 的单个 JSON 对象，不要任何额外文字。

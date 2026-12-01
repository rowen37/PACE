# 街单元（stroll unit）图构建，2026-11-18

入口：`experiments/street_unit_graph.py`。产物：`data/processed/nyc-street-units-2026-11-18/<area>/`
（streets.geojson / street_graph.json / street_vectors.npz ＋根目录 manifest.json，含输入哈希与全部规则）。

## 单元与规则（零手设阈值）

- **单元**＝冻结 OSM 具名街道（与 block 多边形化同一批 DIVIDERS 线、同一套标签规则）在
  路口节点（≥2 条此类街共享的节点）切分出的街段。弃用两个早先候选并留证据：
  逐步行段（street_face_pilot：POI 支撑崩塌）、同源线跨界配对（实测为 5–22 m 过街通道，
  非沿街面）。
- **POI 吸附**＝最近街段（垂直距离 argmin，无截断）；类别经全类目 90 维词表
  （训练区拟合＋UNK）。**定侧**＝街段规范方向（较小节点 id → 较大）与 POI 偏移的叉积符号；
  n_left/n_right 作为两个独立计数标量保留，绝不平摊。
- **W1-P 街版配方**：sqrt(类别份额)＋log1p(n)＋log1p(n/长度)＋熵/log90＋log1p(n_left/右)
  ＋零 POI 指示位；scaler 仅在训练区（HY＋Flushing）拟合、总体标准差；
  向量拼装沿用 build_w1 实际实现（POI 视角整体 unit 归一化），与 block 版 W1-P 可比。
- **图边**＝共享路口节点；街→block 关联＝步行段最近街段（同样最近规则）。
- 步行视角列同步导出（log1p 长度、cos2θ/sin2θ、路口度数、log1p 步行长/街长）。

## 验证摘要（详见 manifest）

| 区 | 街段 | 图边 | POI 回收 | 均值 POI/街 | 吸附中位 | 单侧街 |
|---|---:|---:|---:|---:|---:|---:|
| SoHo | 247 | 577 | 5445/5445 | 22.0 | 14.8 m | 64 |
| NoMad | 218 | 483 | 10195/10195 | 46.8 | 19.0 m | 65 |
| Hudson Yards | 179 | 319 | 1597/1597 | 8.9 | 21.2 m | 56 |
| Flushing | 261 | 538 | 3242/3242 | 12.4 | 20.6 m | 74 |

poi_view 维度 96（90＋5＋1），单位范数校验通过；孤立街 ≤1/区。SoHo POI 最多的街为
Mercer/Broadway/Lafayette/Wooster（常识校验通过）； Broadway 出现 左=140/右=0 的整段
单侧商业，n_left/n_right 结构信息真实存在。

## 下游接口

- GAT 街图：节点特征＝street_vectors.npz（poi_view；视角消融时另加 walk_columns），
  边＝street_graph.json。
- 关系头监督与评价沿用 W5 接口题（题面即"两块之间这条街"）与边界 F1；
  AOI 街集→block 投影用 streets.geojson 的 blocks 属性。
- 基线对齐：block 版 W1-P 冻结结果不动；街版 W1-P（cosine＋街图 CL 树）为新增对照线。

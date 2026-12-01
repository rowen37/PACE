# Infomap 步行可达性修正版对照

日期：2026-11-16。结论：修正版在 NoMad 的旧画像边界指标上优于旧 Infomap 规则和当前 GAT baseline，略低于类别比例；在 SoHo 与 Hudson Yards 上更差。分区对随机种子更稳定，但目前没有证据支持整体替换 baseline，也没有验证混合片区的推荐价值。

## 这次实际改了什么

原子仍是原来的 block，只在既有步行邻接之间连边，使用标准两层、无向 Infomap，默认 Markov time 1、单次试验，随机种子 13、29、53。不设相似度门槛、目标片区数或可达距离截断。

旧规则使用 `(1 + cosine) / 2`。修正版完全移除类别相似度：

1. 每个 POI 对应到本 block 最近的步行路段；精确等距时按 edge_id 稳定排序。
2. 计算 POI 到相邻 block 共享步行接口的距离：垂直路段的距离 + 沿路段距离 + 块内路网最短距离。
3. 对相邻块的每对 POI，取经一个共享接口的最短连接距离。
4. 该块间边权为这些 POI 对的 `1 / 连接距离` 之和。不可达 POI 对贡献零。

因此，餐饮与服装可以因为走得近而有强联系；同类 POI 没有额外优待。倒数距离是本次预先固定的阻抗定义，没有拟合衰减指数或平滑 epsilon。这是一种假设的商业可达性模型，不是测得的人流。多个 POI 的贡献相加，意味着 POI 多的街区可能拥有较大的联系总量，这也是需要审视的建模假设。

POI 到最近步行线的距离不等于真实入口通行距离。此版本也没有直接观测店门、空白墙、景观或过街舒适度。没有 POI 或没有可达路径时不编造距离；商业权重为零。这个做法仍可能排除实际有价值的无 POI 中继走廊，因此不能视为完整的步行体验模型。

## 比较对象与输入

- **修正版 Infomap**：上述步行可达性边权；3 个优化种子。
- **旧规则 Infomap 重跑**：当前冻结 POI GAT 的余弦边权；3 个模型种子 × 3 个优化种子，完整报告 9 次，不挑最好结果。
- **历史 Infomap 原结果**：SoHo/HY 的旧 POI+建筑+步行等权拼接分组，逐种子精确重放验证。NoMad 之前没有该历史分组。历史版本的表征和 POI 范围不同，不能作为只改边权的严格单因素对照。
- **当前 GAT baseline**：冻结的无节点步行距离版本，原步行相邻完全链接合并树。
- **类别比例 baseline**：相同全类别 POI、冻结 HY+Flushing 词表和 UNK，原完全链接树。
- **纯步行 Infomap**：每条原邻接的权重等于共享接口数，不使用 POI；用于检查商业可达性是否优于单纯网络连接。

没有训练。SoHo 和 NoMad 复用保存的向量；HY 使用相同冻结 checkpoint 推理。HY 本身属于 GAT 训练区，因此这里只作开发诊断。三个区域使用当前全类别输入，分别为 5,445、1,597、10,195 个 POI。

所有 Infomap 分组与 baseline 合并树在读取人工答案之前冻结。baseline 的层仅由 001 选择，002 只用于审计；Infomap 不使用人工标签选择分区或种子。本次脚本没有修改默认主管线、原始数据、标注或历史输出。

## 统一评价口径

主表统一只评价两端都有 POI 的步行邻接边；baseline 也在这个范围内用原 001 平滑 Welch t 公式选层，避免缺 POI 块制造虚假边界。NoMad/SoHo/HY 分别有 55/59/28 个有 POI 的块，84/91/40 条评价边。全部原子块仍保留在输出里，缺失块没有从合并树中删除。

分数为 002 的三字段画像（街面、店门密度、连续性）在组内边的一致率减去跨组边的一致率。正值表示组内更一致，负值相反。它是旧目标下的诊断分数，**不等于推荐准确率，也不直接认证吃逛互补**。

| 区域 | 修正版 Infomap | 旧规则 Infomap 重跑 | 历史 Infomap 原分组 | 当前 GAT baseline | 类别比例 baseline | 纯步行 Infomap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NoMad | +0.161 | +0.127 | 无历史结果 | +0.116 | +0.173 | +0.072 |
| SoHo | −0.143 | −0.069 | +0.003 | +0.076 | +0.135 | −0.067 |
| Hudson Yards | −0.219 | +0.068 | +0.066 | −0.175 | −0.009 | +0.053 |

均值只作描述性比较：不同随机种子不是独立地区样本，不能把 9 次重跑当成 9 次独立验证。详细逐次组数、组内/跨组边数与原始一致率见 `comparison.json`。

为与此前报告衔接，另保存所有边参与选层和审计的旧口径。该口径下的既有 GAT 分组和分数已逐种子精确复现。这里 NoMad baseline 的 0.116 不应与此前包含缺失边的 0.038 直接计算改善倍数。

## 片区大小与稳定性

下表只数包含有 POI 块的组；纯缺失组另外保留，不冒充商业片区。

| 区域 | 修正版各次组数 | GAT baseline 各次组数 | 类别比例组数 |
| --- | --- | --- | ---: |
| NoMad | 8 / 7 / 7 | 22 / 39 / 27 | 10 |
| SoHo | 7 / 8 / 8 | 15 / 7 / 17 | 17 |
| Hudson Yards | 5 / 5 / 5 | 3 / 27 / 26 | 24 |

NoMad 修正版最大组为 9/10/10 个有 POI 的块；类别比例最大组为 25 个。修正版没有再次出现把全部有 POI 块吞进一组的情况。

修正版三种子平均 ARI：NoMad 0.903、SoHo 0.896、HY 1.000。同一 GAT 图上仅改变旧 Infomap 优化种子的平均 ARI 分别为 0.662、0.720、0.447。稳定性只说明随机性较低，不意味着更符合人的体验；HY 就是稳定但画像评分偏差的例子。

HY 修正版把 28 个有 POI 的块中的 19 个合为一组。其权重最大的五条边占总权重约 56.6%。这些观察与 POI 数量和近距离联系主导分区的解释相符，但本次没有进一步改权重或运行事后消融，不能当作已经识别了唯一因果。

## 实现验收和产物

- 解析几何例子验证路段外距离、沿路距离和接口距离之和。
- 验证缺步行数据和不连通时保持不可达，没有回填固定米数。
- 验证路段输入顺序不影响 POI 关联。
- 验证 Infomap 孤立节点处理与全局权重缩放不变性。
- 每个输出覆盖全部 block 恰好一次，所有组在原步行图上连通。
- 历史 Infomap 分组精确重现；既有 GAT 结果在旧评分口径下精确重现。
- 冻结前后所有记录的输入、checkpoint、依赖脚本和标注 SHA256 一致。

输出目录：`outputs/infomap_walk_accessibility_2026-11-16/`。

- `protocol.json`：评分前固定的方法、假设、输入哈希。
- `frozen_partitions.json`：所有 Infomap 分组和 baseline 完整合并树。
- `*_walk_accessibility.json`：逐边权重、可达 POI 对数量、POI-路段关联及覆盖诊断。
- `comparison.json`、`summary.csv`：全部评价结果。
- `partition_comparison.png`、`.pdf`：固定种子 13 的三地区四方法分区图，未挑最佳种子。
- `checks.log`、`source/`、`artifact_sha256.json`：检查记录、脚本快照、输出哈希。

复现：

```sh
.venv/bin/python -B experiments/infomap_walk_accessibility.py prepare \
  --output outputs/infomap_walk_accessibility_repeat
.venv/bin/python -B experiments/infomap_walk_accessibility.py score \
  --output outputs/infomap_walk_accessibility_repeat
.venv/bin/python -B experiments/infomap_walk_accessibility_checks.py
uv run --no-project --with matplotlib python experiments/infomap_walk_accessibility_report.py \
  --output outputs/infomap_walk_accessibility_repeat
```

本轮结论只支持把步行可达性 Infomap 保留为候选生成对照。它没有全面胜出；也没有自动补齐“是否适合整体推荐”的目标与评价缺口。

# 文献证据台账（盘问复查用）

日期：2026-11-19。全部数字为 OpenAlex `cited_by_count` 实查值（当日），检索式与回复存于当日会话；Google Scholar 计数通常更高，写论文时重核。本文件是 [RESEARCH_TOPIC_2026-11-19.md](RESEARCH_TOPIC_2026-11-19.md) 的证据底账，供撰写 12 轮盘问复查文档使用。

## 已核实的锚点（按引用数降序）

| 论文 | Venue | 年 | 引用 | 用途 |
| --- | --- | ---: | ---: | --- |
| Travel and the Built Environment: A Meta-Analysis（Ewing & Cervero） | JAPA | 2010 | 6,546 | 建成环境-步行总锚；给分不给边界 |
| Introducing the "15-Minute City"（Moreno et al.） | Smart Cities | 2021 | 2,679 | 可达性政策势能；居住视角局限 |
| ChatGPT outperforms crowd workers（Gilardi et al.） | PNAS | 2023 | 2,607 | "为何不用 LLM 标注"轮；人金标 vs MLLM 预筛定位 |
| The development of a walkability index（Frank et al.） | Health & Place | 2009 | 1,503 | 步行指数族；范围是输入 |
| Discovering regions of different functions（Yuan et al.） | **KDD** | 2012 | 1,284 | 功能区发现顶会锚；格子+出租车流，无步行约束无人判 |
| The orienteering problem: A survey | EJOR | 2010 | 1,194 | 时长/预算模块方法族（+2016 变体综述 779） |
| Measuring human perceptions of large-scale urban region using ML | Landscape & Urban Planning | 2018 | 893 | 街景感知规模化；感知维度≠逛的模式 |
| The shortest path to happiness（Quercia et al.） | **ACM Hypertext**（核读修正，非 ICWSM） | 2014 | 458 | 端点间路线打分 ≠ 范围发现（摘要已验：给定端点间推荐，众包 beauty/quiet/happy 投票 3.3K 人，Flickr 验证） |
| Travel and the Built Environment: A Synthesis（Ewing & Cervero） | Transportation Research Record（核读修正） | 2001 | 2,289 | 同族早期综述 |
| REDCAP（Guo） | IJGIS | 2008 | 373 | 连通约束层次聚类=我们 merge tree 的方法族；必须引并区分 |
| Bill Hillier's Legacy: Space Syntax 综述 | — | 2021 | 420 | 街道单元合法性（+Natural movement 121、Ranking spaces 182） |
| Validation of Walk Score®（Duncan et al.） | J. Physical Activity & Health? | 2011 | 595 | walkability-as-a-service 需求证明 |
| Can Virtual Streetscape Audits Reliably Replace Physical Audits? | J Urban Health | 2010 | 277 | GSV 审计仪器效度锚 |
| Using GSV to Audit the Built Environment: Inter-rater Reliability（Rundle et al.） | Annals Behavioral Medicine | 2012 | 261 | κ 范围基准——我们 0.30-0.51 在该文献报告区间内 |
| Egohoods（Hipp & Boessen） | Criminology | 2013 | 230 | 街道中心缓冲的连续"波浪"单元取代非重叠行政单元；9 城犯罪证据显示单元选择改变结论（核读修正：非问卷法） |
| Project Sidewalk | **CHI** | 2019 | 219 | 街道级众包审计规模化先例 |
| Salient neighborhood boundaries（Coulton et al.） | 期刊待核 | 2007 | 126 | 核读重定位：轻松步行/驾车**距离量级**的感知（909 名十二年级女生；步行均值 ~14.8 分钟），个体变异大且预测变量解释力低——支撑"时长是自然感知单位"与 ±20% 敏感性设计，**不再用作**"边界≠行政"证据 |
| A Survey of POI Recommendation in LBSN | — | 2015/16 | 124/130 | POI 推点不推范围（另 5 篇综述 64-146） |
| MVURE | **IJCAI** | 2020 | 164 | 城市区域表征顶会线（+MGFN IJCAI22 111、CIKM23 21、TKDE21 78） |
| Urban safety perception via MLLM+SVI | Cities | 2025 | 115 | MLLM+街景正在到来——我们的人判认证恰是新浪潮缺的验证层 |
| Personalized Itinerary w/ Queuing | ICDM? | 2017 | 105 | 行程规划=命令式序列（+WWW18 must-see 89、2011 social 144、2010 GPS 129） |
| Street view imagery-based built environment auditing tools: systematic review | IJGIS | 2024 | 54 | 仪器谱系最新综述 |
| A survey of route recommendations | — | 2024 | 67 | 路线推荐综述：无"范围推荐"类目 |
| Detecting Urban Polycentric Structure from POI | — | 2019 | 108 | 功能区族代表（该线 14-108） |
| Typology of City Walk development（urban wandering） | — | 2025 | 0 | "city walk"方法论文检索为空的最强证据 |

**空赛道证据**：OpenAlex 检索 "city walk route recommendation" 无方法论文命中（2025 年类型学文章 0 引用）。

## 补查锚点（2026-11-19 第二批，已并入主提案盘问）

| 论文 | Venue | 年 | 引用 | 用途 |
| --- | --- | ---: | ---: | --- |
| Normal walking speed: a descriptive meta-analysis（Bohannon & Andrews） | Physiotherapy | 2011 | 1,141 | 4.5 km/h 常数出处（舒适步速 meta） |
| Outdoor Walking Speeds of Apparently Healthy Adults | Sports Medicine | 2020 | 209 | 户外步速专门 meta（≈1.2–1.4 m/s） |
| A Comparative Study of Modern Inference Techniques...（Kappes et al.，多割系） | IJCV | 2015 | 212 | M3 边界分区候选：多割 vs 全尺度树 |
| Revisiting the Spatial Definition of Neighborhood Boundaries: Functional Clusters | J. Urban Technology | 2021 | 50 | 撞车检查：邻里级功能簇重划 |
| The Nature of Neighborhoods: Big Data vs Atlanta NPU | Annals of the AAG | 2019 | 44 | 撞车检查：数据驱动邻里地理（旗舰地理期刊） |
| Unsupervised geographical knowledge discovery from street level + network | SIGSPATIAL GeoAI Workshop | 2019 | 38 | 撞车检查：最近邻（workshop 级，非正式会议） |

**撞车检查结论**：街道级 + 步行连通 + 人判认证 + 预算的交集无人占据；最近邻全部在邻里尺度、以行政单元为参照、无行人感知验证、无服务任务（详见主提案"撞车检查结论"节）。

## 待办状态（2026-11-19 更新）

- [x] 步行速度 meta（Bohannon 1,141 + 户外 meta 209）
- [x] Multicut（Kappes IJCV 2015，212）
- [x] 撞车检查（三篇最近邻已定位并写入区分）
- [x] 12 轮盘问 + 模块级定案：直接写入 [RESEARCH_TOPIC_2026-11-19.md](RESEARCH_TOPIC_2026-11-19.md)（未新增文件）

## 核读记录（2026-11-19 第三轮：对全部内容断言做摘要级验证）

方法：逐篇重建摘要（OpenAlex abstract_inverted_index / Europe PMC / arXiv API；Elsevier 与 PubMed 页面拦截，Semantic Scholar 限流）。结论分级：成立 / 修正 / 原辩护不成立 / 待全文。

| 断言处 | 核读结论 | 处置 |
| --- | --- | --- |
| AAG 2019 邻里重划 | 成立且更远：档案+社会空间理论批判 NPU 制度，非算法分区 | 撞车节微调 |
| JUT 2021 功能簇 | 成立；数据 = **Google Places POI**——数据侧最近邻；政策诊断目的 | 撞车节标明 |
| GeoAI 2019 ConvPCA | **修正**：表征降维（潜变量可视化+城市属性预测），非分区/边界发现 | 从撞车组降级 |
| Yuan KDD 2012 | **修正**：**干道围合区块**（非格子）+ POI 主题模型 + 1.2 万出租车轨迹；无步行约束、无感知验证 | 盘问 R1 措辞 |
| MVURE（IJCAI20）/ROMER（CIKM23） | 成立：mobility/POI/check-in 视图 → 土地利用分类、犯罪预测；无街道级验证 | 保持 |
| Rundle 2012 | **原辩护不成立**：mean PABAK **0.84**、95% 条目 ≥0.60（多为客观二元条目）——我方 κ 0.30–0.51 明显低于此锚 | R4 重写 |
| IJGIS 2024 综述 | 成立：96 研究；**客观属性信度系统性高于主观感知类**；71% 用 validated 工具；缺口含"标准化数据集" | R4 新锚 + M8 依据 |
| Frank 2009 | 文档核心断言成立（给定范围、给分）；指数**组件清单摘要未列**（仅 parcel-level + travel survey 验证） | 组件清单标待全文 |
| Bohannon 2011 | **数值修正**：0.94–1.43 m/s（正常配速，41 研究/23,111 人；端点为男 40-49 与女 80-99） | R11 更新 |
| Sports Medicine 2020 | 成立且精确化：户外 usual **1.31 m/s**（95%CI 1.27–1.35）、slow 0.82、fast 1.72；35 研究/14,015 人。4.5 km/h=1.25 位于 slow 与 usual 之间，契合闲逛配速 | R11 主锚 |
| Kappes IJCV 2015 | **降级**：结构化离散能量最小化基准（32 技术/2,453 实例/OpenGM2）；摘要未明列多割 | 描述改写；多割锚换下条 |
| ClusterFuG 2023 | 新锚已验："multicut (a.k.a. weighted correlation clustering)"用于聚类，可扩展至数万节点 | M3/R6 引用 |
| REDCAP 2008 | **加强**：six 方法家族含 **Full-Order-CLK（完全连接+全序连通约束）= E4 树的正统前身**；层次全尺度；O(n²logn)；2004 选举数据 | R6 区分点 |
| OP（EJOR 2010/2016 + 2025 arXiv） | 成立：预算下最大化收益路径；应用含 tourist guide；方法族 exact/heuristic/metaheuristic/learning | 保持 |
| LUP 2018 感知测量 | **待全文**：Elsevier 拦截、OpenAlex 无摘要、S2 限流——维度断言不可核 | 降级为"感知测量规模化存在"；维度描述删除 |
| Cities 2025 MLLM | 标题级验证（无摘要可获） | wave 级断言保留，标待全文 |
| WWW 2018 must-see | 成立（verbatim）：有序访问序列、时间预算、Flickr 七城、无范围输出 | 保持 |
| Quercia 2014 | 成立；**venue 修正：ACM Hypertext，非 ICWSM** | 已改表 |
| Duncan 2011 | 成立：对 GIS 指标（intersection density、retail density、land-use mix）于 street network buffer 验证；样本为儿童课后项目住址（居住视角） | 加细节 |
| Project Sidewalk CHI 2019 | 成立：797 用户 / 205,385 标签 / 2,941 英里 DC；多数投票；质量-规模-准确性权衡 | 保持 |
| Gilardi PNAS 2023 | 成立：纯文本任务（relevance/stance/topics/frames，n=6,183；+25pp；$0.003/条）——MLLM 判街景立面序数无证据 | R12 保持 |
| E&C 2010 | 成立+金句：**"Walking is most strongly related to land use diversity, intersection density, and the number of destinations within walking distance"**；弹性上限 \|·\|≤0.39 | 升级为 M2 特征依据 |
| Moreno 2021 | 成立：chrono-urbanism、SDG 11、疫情语境；摘要无访客探索/休闲步行 | 保持 |
| Coulton 2007 | **锚重定位**（见上表行） | 已改表 |

**覆盖告警（流程暗角）**："city walk 检索为空"仅覆盖 OpenAlex 英文索引；**CNKI/中文文献与部分 arXiv 未覆盖**，且 OpenAlex 摘要缺失率非零。投稿前必须：① 人工 CNKI 检索（citywalk/商圈识别/街道商圈边界）；② 上表"待全文"两项（LUP 2018 维度、Cities 2025 评估方式）与 Frank 组件清单做全文核对；③ Google Scholar 逐条重核引用数。

**本轮自查结论**：撞车判断经核读后**方向不变、描述更准**（四点区分成立）；最大的实质修正是 R4（仪器效度辩护原本不诚实，已重写为"承认低于客观二元基准 + 主观构念异质性论证 + 行动项"）。

已规划的 12 轮（备忘）：①KDD 功能区 ②SIGIR/RecSys 任务定义 ③个性化/意图 ④CHI 仪器效度 ⑤交通网络天真性 ⑥NeurIPS 方法新颖性 ⑦规模化/多城市 ⑧CVPR 端到端街景 ⑨ICDE 许可复现 ⑩构念效度 ⑪orienteering 时长 ⑫Gilardi LLM 标注。

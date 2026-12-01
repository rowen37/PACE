# 街图自监督竞赛（封闭预注册），2026-11-18

## 目的与红线

在街单元（stroll unit）图上，比较顶会自监督方法对分区质量的影响。两条红线（继承
WORKFLOW_BENCHMARK_REVIEW 交接项与用户 2026-11-17 指令）：

1. **封闭方法清单**：只比本文档注册的五个 arm，不逐个试到"涨分为止"；
   新方法进入必须先修订本文档再运行。
2. **不做事后赢家挑选与事后归因**：全部 arm、全部种子、全部区都报告；
   机制解释只允许在看到结果后作为**假设**写明，正式采纳（切换管线默认）必须等
   W5 双标注金标上的边界 F1。

## 参照（冻结于运行之前）

非正式外部参照＝上一轮网络共识检索（Reddit/攻略/花区指南，来源见对话记录
2026-11-18），按显式街名＋显式界街纬度带规则编码，构建脚本内联于
`experiments/street_ssl_tournament.py`（带来源注释）：

- soho_cast_iron_core：Broadway＋西侧 Prince/Spring/Wooster/Greene/Mercer/West Broadway，
  Houston–Canal 纬度带内（Fodor's/TheStorefront/购物指南共识）。
- nolita：Mulberry/Elizabeth/Mott/Kenmare/Cleveland Place（r/AskNYC、
  malefashionadvidence 指南将其作为独立区域）。
- nomad_core：5th Avenue＋Broadway，23–30 街纬度带（Mad Sq Park 锚点＋NoMad Piazza 共识）。
- flower_district：6th Avenue（26–29 街带）＋West 28th Street（花区指南）。

该参照是**草稿级外部三角验证**，明确不是注册评价；它的边界 F1 不用于切换管线。

## 方法清单（全部共享冻结配置的常数类）

| arm | 来源 | 常数出处 |
|---|---|---|
| raw-STAT（统计对照） | 已有 street_cl_baseline | — |
| GraphMAE | CIKM'22（W4 配方） | 冻结配置 paper_or_official（mask .3, SCE α=2） |
| DGI | ICLR'19 | 官方实现规则（特征行打乱负例、sigmoid 读出、双线性判别器） |
| BGRL | ICLR'22 | 论文默认（EMA 0.99；视图＝边丢弃 .3＋特征掩蔽 .3） |
| VICReg | ICLR'22（W3-VIC 配方） | 冻结配置（25/25/1，target 1.0，eps 1e-4，mask .2 双视图） |

共享：编码器结构＝W3 ViewEncoder（宽 64、4 头、2 层）；训练区 HY＋Flushing；
Adam lr 2e-4 wd 2e-5、50 epoch、种子 13/29/53；解码器＝cosine＋CL 树＋模块度切层
（与统计基线完全一致）。

## 预注册报告项（每个 arm×种子×区全部输出）

参照边界 F1（参照街集诱导的逐边 merge/separate vs 分区切边）、逐参照 IoU、
组数、最大组占比、种子间边界一致率、与统计基线 ARI。
判定规则：本轮**不产生管线切换决定**；唯一预先声明的不通过条件＝退化
（最大组占比≥0.9 视为记录性失败标注，不剔除）。

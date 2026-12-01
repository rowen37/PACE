# 冻结 POI 字段与类别层级完整清单

日期：2026-11-17。仅清点，不修改数据或决定字段选择。

以下是本项目四区原始快照实际出现的字段，不是 Overture 最新 schema 的承诺。有效内容指至少存在一个非空、非 null 的后代值；覆盖按 POI 去重计数，空品牌对象不计有效。

| 区域 | 原始文件 POI 数 | 当前 block 输入保留数 |
|---|---:|---:|
| hudson_yards | 2416 | 1597 |
| flushing | 4034 | 3242 |
| soho | 8272 | 5445 |
| nomad | 16768 | 10195 |
| 合计 | 31490 | 20479 |

原始文件包含当前 block 样本之外的记录。原始覆盖率和模型实际使用记录的覆盖率分开报告。

## 当前处理保留的内容

`geometry`、源 `id` 改名的 `place_id`、派生 `block_id`、`confidence`，以及 `taxonomy.hierarchy[:2]` 拼接的 `category`。当前处理排除缺少二层 hierarchy 的记录，再执行唯一 block 归属检查。其余下表字段没有进入当前 POI 节点特征。

## 所有实际字段路径

`[]` 表示数组元素。覆盖率的分母分别是原始 31,490 条、当前保留记录总数；父字段有内容不代表每个子字段都有内容。

| 完整路径 | 观察到的 Python 类型 | 原始有效 POI 数 | 当前保留中有效数 |
|---|---|---:|---:|
| `geometry` | dict | 31490 | 20479 |
| `geometry.coordinates` | list | 31490 | 20479 |
| `geometry.coordinates[]` | float | 31490 | 20479 |
| `geometry.type` | str | 31490 | 20479 |
| `id` | str | 31490 | 20479 |
| `properties` | dict | 31490 | 20479 |
| `properties.addresses` | list | 31489 | 20478 |
| `properties.addresses[]` | dict | 31489 | 20478 |
| `properties.addresses[].country` | NoneType / str | 31489 | 20478 |
| `properties.addresses[].freeform` | NoneType / str | 30984 | 20240 |
| `properties.addresses[].locality` | NoneType / str | 31465 | 20461 |
| `properties.addresses[].postcode` | NoneType / str | 30969 | 20243 |
| `properties.addresses[].region` | NoneType / str | 31467 | 20463 |
| `properties.basic_category` | str | 29576 | 20479 |
| `properties.brand` | dict | 1552 | 1048 |
| `properties.brand.names` | dict | 1552 | 1048 |
| `properties.brand.names.common` | NoneType | 0 | 0 |
| `properties.brand.names.primary` | NoneType / str | 1552 | 1048 |
| `properties.brand.names.rules` | NoneType / list | 1 | 0 |
| `properties.brand.names.rules[]` | dict | 1 | 0 |
| `properties.brand.names.rules[].between` | NoneType | 0 | 0 |
| `properties.brand.names.rules[].language` | str | 1 | 0 |
| `properties.brand.names.rules[].perspectives` | NoneType | 0 | 0 |
| `properties.brand.names.rules[].side` | NoneType | 0 | 0 |
| `properties.brand.names.rules[].value` | str | 1 | 0 |
| `properties.brand.names.rules[].variant` | str | 1 | 0 |
| `properties.brand.wikidata` | NoneType / str | 108 | 86 |
| `properties.confidence` | float | 31490 | 20479 |
| `properties.emails` | list | 7361 | 4833 |
| `properties.emails[]` | str | 7361 | 4833 |
| `properties.names` | dict | 31490 | 20479 |
| `properties.names.common` | NoneType | 0 | 0 |
| `properties.names.primary` | str | 31490 | 20479 |
| `properties.names.rules` | NoneType / list | 24 | 18 |
| `properties.names.rules[]` | dict | 24 | 18 |
| `properties.names.rules[].between` | NoneType | 0 | 0 |
| `properties.names.rules[].language` | NoneType / str | 1 | 0 |
| `properties.names.rules[].perspectives` | NoneType | 0 | 0 |
| `properties.names.rules[].side` | NoneType | 0 | 0 |
| `properties.names.rules[].value` | str | 24 | 18 |
| `properties.names.rules[].variant` | str | 24 | 18 |
| `properties.operating_status` | str | 24830 | 17043 |
| `properties.phones` | list | 25243 | 16653 |
| `properties.phones[]` | str | 25243 | 16653 |
| `properties.socials` | list | 12570 | 7650 |
| `properties.socials[]` | str | 12570 | 7650 |
| `properties.sources` | list | 31490 | 20479 |
| `properties.sources[]` | dict | 31490 | 20479 |
| `properties.sources[].between` | NoneType | 0 | 0 |
| `properties.sources[].confidence` | NoneType / float | 31490 | 20479 |
| `properties.sources[].dataset` | str | 31490 | 20479 |
| `properties.sources[].license` | str | 31490 | 20479 |
| `properties.sources[].property` | str | 31490 | 20479 |
| `properties.sources[].provider` | str | 31490 | 20479 |
| `properties.sources[].record_id` | NoneType / str | 31490 | 20479 |
| `properties.sources[].resource` | str | 31490 | 20479 |
| `properties.sources[].update_time` | str | 31490 | 20479 |
| `properties.sources[].version` | str | 31490 | 20479 |
| `properties.taxonomy` | dict | 29545 | 20479 |
| `properties.taxonomy.alternates` | NoneType / list | 30 | 18 |
| `properties.taxonomy.alternates[]` | str | 30 | 18 |
| `properties.taxonomy.hierarchy` | list | 29545 | 20479 |
| `properties.taxonomy.hierarchy[]` | str | 29545 | 20479 |
| `properties.taxonomy.primary` | str | 29545 | 20479 |
| `properties.version` | int | 31490 | 20479 |
| `properties.websites` | list | 23404 | 15765 |
| `properties.websites[]` | str | 23404 | 15765 |
| `type` | str | 31490 | 20479 |

## taxonomy 可截断位置

`basic_category`、`taxonomy.primary`、`taxonomy.alternates` 和 `taxonomy.hierarchy` 是分别保存的字段；不能假设前两者总是等于 hierarchy 的同一层。只保留前 k 层时，短于 k 的路径应保留实际全长，不补造子类。直接使用 primary 也须保留其原始 hierarchy 以便追溯。

| hierarchy 实际长度 | 原始 POI 数 | 当前保留 POI 数 | 原始完整路径示例 |
|---|---:|---:|---|
| 0 | 1945 | 0 | 无 hierarchy |
| 1 | 1178 | 0 | travel_and_transportation |
| 2 | 5547 | 4060 | food_and_drink → restaurant |
| 3 | 15089 | 10985 | services_and_business → home_service → contractor |
| 4 | 6123 | 4324 | health_care → outpatient_care_facility → diagnostics_imaging_or_lab_service → doctors_office |
| 5 | 1422 | 980 | services_and_business → b2b_service → manufacturer → machinery_and_tool_manufacturer → industrial_equipment_manufacturer |
| 6 | 186 | 130 | food_and_drink → restaurant → european_restaurant → mediterranean_restaurant → italian_restaurant → pizza_restaurant |

全部实际完整路径见 [taxonomy_paths.txt](../outputs/poi_field_inventory_2026-11-17_v3/taxonomy_paths.txt)；逐路径、逐地区计数见 [taxonomy_paths.json](../outputs/poi_field_inventory_2026-11-17_v3/taxonomy_paths.json)。

## 字段含义与边界

- `names.primary/common/rules`：地点名称及命名规则；本快照 common 全为 null。rules 中的字段逐项列在上表，未见有效值的也保留。
- `brand.names.* / brand.wikidata`：品牌名和 Wikidata 标识；不能将有 brand 对象等同于有品牌信息。
- `taxonomy.hierarchy`：完整类别路径；`taxonomy.primary`：主类别；`alternates`：备选类别；`basic_category`：另存的基础类别。
- `operating_status`：经营状态，不是每日营业时间。
- `websites/socials`：网址和社交账号链接，不含网站正文、帖子、评论或点赞数。
- `addresses/phones/emails`：地址与联系字段；未在文档展示具体联系方式。
- `sources[]`：来源、许可、属性路径、记录 ID、更新时间、来源置信度等；feature 级 version 与 source 级 version 分列。
- 本快照没有评分、评论正文、营业时间表、真实入口、楼层、可直接确认的街面氛围字段。
- 字段缺失、显式 null、空数组/对象、有效值的详细类型/出现情况可从 fields.json 区分，不默认它们具有相同语义。

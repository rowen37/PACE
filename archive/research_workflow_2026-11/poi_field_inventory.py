"""Inventory actual frozen POI fields and taxonomy paths; source files read-only."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AREAS = ("hudson_yards", "flushing", "soho", "nomad")


def read(path):
    return json.loads(path.read_bytes())


def meaningful(v):
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, (list, dict)):
        return any(meaningful(x) for x in (v.values() if isinstance(v, dict) else v))
    return True


def fields(value, path, out):
    row = out.setdefault(path, {"types": set(), "effective": False,
                                "explicit_null": False, "empty_value": False})
    row["types"].add(type(value).__name__)
    row["effective"] |= meaningful(value)
    row["explicit_null"] |= value is None
    row["empty_value"] |= isinstance(value, (str, list, dict)) and len(value) == 0
    if isinstance(value, dict):
        for k, v in value.items():
            fields(v, f"{path}.{k}" if path else k, out)
    elif isinstance(value, list):
        for v in value:
            fields(v, path + "[]", out)


def main(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    stats = defaultdict(lambda: {"types": set(), "present": Counter(), "effective": Counter(),
                                "retained_effective": Counter(), "explicit_null": Counter(),
                                "empty_value": Counter()})
    sizes, depths, retained_depths, sources = {}, {}, {}, {}
    categories = {}
    examples = {}
    for area in AREAS:
        source = ROOT / "data/raw/nyc/2026-11-09" / f"{area}_places.geojson"
        base = "nyc-full-taxonomy-nomad-2026-11-16" if area == "nomad" else "nyc-full-taxonomy"
        processed_path = ROOT / "data/processed" / base / area / "places.geojson"
        retained = {r["properties"]["place_id"] for r in read(processed_path)["features"]}
        rows = read(source)["features"]
        sizes[area] = {"raw": len(rows), "retained": len(retained)}
        depths[area], retained_depths[area] = Counter(), Counter()
        for r in rows:
            seen = {}
            fields(r, "", seen)
            for path, item in seen.items():
                if not path:
                    continue
                target = stats[path]
                target["types"].update(item["types"])
                target["present"][area] += 1
                target["explicit_null"][area] += int(item["explicit_null"])
                target["empty_value"][area] += int(item["empty_value"])
                if item["effective"]:
                    target["effective"][area] += 1
                    if r["id"] in retained:
                        target["retained_effective"][area] += 1
            props = r["properties"]
            hierarchy = (props.get("taxonomy") or {}).get("hierarchy") or []
            depth = len(hierarchy)
            depths[area][depth] += 1
            if r["id"] in retained:
                retained_depths[area][depth] += 1
            if hierarchy:
                key = "/".join(hierarchy)
                item = categories.setdefault(key, {"path": hierarchy, "depth": depth,
                    "raw_counts": Counter(), "retained_counts": Counter()})
                item["raw_counts"][area] += 1
                if r["id"] in retained:
                    item["retained_counts"][area] += 1
                if depth not in examples or (r["id"] in retained and not examples[depth]["retained"]):
                    examples[depth] = {"hierarchy": hierarchy, "primary": (props.get("taxonomy") or {}).get("primary"),
                                       "basic_category": props.get("basic_category"),
                                       "retained": r["id"] in retained}
        for p in (source, processed_path):
            sources[str(p.relative_to(ROOT))] = sha256(p.read_bytes()).hexdigest()
    serial = {path: {**row, "types": sorted(row["types"])} for path, row in sorted(stats.items())}
    report = {"scope": "actual fields in the four frozen raw files; effective means a non-empty non-null descendant, counted once per POI",
              "areas": sizes, "raw_depth_counts": depths, "retained_depth_counts": retained_depths,
              "fields": serial, "examples_by_depth": examples, "source_sha256": sources}
    (output / "fields.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    (output / "taxonomy_paths.json").write_text(json.dumps(sorted(categories.values(), key=lambda x: x["path"]), indent=2, ensure_ascii=False) + "\n")
    (output / "taxonomy_paths.txt").write_text("\n".join(sorted(categories)) + "\n")
    n_raw, n_retained = sum(v["raw"] for v in sizes.values()), sum(v["retained"] for v in sizes.values())
    lines = ["# 冻结 POI 字段与类别层级完整清单\n\n日期：2026-11-17。仅清点，不修改数据或决定字段选择。\n\n",
        "以下是本项目四区原始快照实际出现的字段，不是 Overture 最新 schema 的承诺。",
        "有效内容指至少存在一个非空、非 null 的后代值；覆盖按 POI 去重计数，空品牌对象不计有效。\n\n",
        "| 区域 | 原始文件 POI 数 | 当前 block 输入保留数 |\n|---|---:|---:|\n"]
    lines += [f"| {a} | {sizes[a]['raw']} | {sizes[a]['retained']} |\n" for a in AREAS]
    lines += [f"| 合计 | {n_raw} | {n_retained} |\n\n",
        "原始文件包含当前 block 样本之外的记录。原始覆盖率和模型实际使用记录的覆盖率分开报告。\n\n",
        "## 当前处理保留的内容\n\n",
        "`geometry`、源 `id` 改名的 `place_id`、派生 `block_id`、`confidence`，以及 `taxonomy.hierarchy[:2]` 拼接的 `category`。",
        "当前处理排除缺少二层 hierarchy 的记录，再执行唯一 block 归属检查。其余下表字段没有进入当前 POI 节点特征。\n\n",
        "## 所有实际字段路径\n\n`[]` 表示数组元素。覆盖率的分母分别是原始 31,490 条、当前保留记录总数；父字段有内容不代表每个子字段都有内容。\n\n",
        "| 完整路径 | 观察到的 Python 类型 | 原始有效 POI 数 | 当前保留中有效数 |\n|---|---|---:|---:|\n"]
    for path, row in serial.items():
        lines.append(f"| `{path}` | {' / '.join(row['types'])} | {sum(row['effective'].values())} | {sum(row['retained_effective'].values())} |\n")
    lines += ["\n## taxonomy 可截断位置\n\n",
        "`basic_category`、`taxonomy.primary`、`taxonomy.alternates` 和 `taxonomy.hierarchy` 是分别保存的字段；不能假设前两者总是等于 hierarchy 的同一层。",
        "只保留前 k 层时，短于 k 的路径应保留实际全长，不补造子类。直接使用 primary 也须保留其原始 hierarchy 以便追溯。\n\n",
        "| hierarchy 实际长度 | 原始 POI 数 | 当前保留 POI 数 | 原始完整路径示例 |\n|---|---:|---:|---|\n"]
    for depth in range(max(examples) + 1):
        nr = sum(c.get(depth, 0) for c in depths.values())
        nt = sum(c.get(depth, 0) for c in retained_depths.values())
        example = " → ".join(examples.get(depth, {}).get("hierarchy", [])) or "无 hierarchy"
        lines.append(f"| {depth} | {nr} | {nt} | {example} |\n")
    lines += ["\n全部实际完整路径见 ", f"[taxonomy_paths.txt](../{output.relative_to(ROOT)}/taxonomy_paths.txt)",
        "；逐路径、逐地区计数见 ", f"[taxonomy_paths.json](../{output.relative_to(ROOT)}/taxonomy_paths.json)", "。\n\n",
        "## 字段含义与边界\n\n",
        "- `names.primary/common/rules`：地点名称及命名规则；本快照 common 全为 null。rules 中的字段逐项列在上表，未见有效值的也保留。\n",
        "- `brand.names.* / brand.wikidata`：品牌名和 Wikidata 标识；不能将有 brand 对象等同于有品牌信息。\n",
        "- `taxonomy.hierarchy`：完整类别路径；`taxonomy.primary`：主类别；`alternates`：备选类别；`basic_category`：另存的基础类别。\n",
        "- `operating_status`：经营状态，不是每日营业时间。\n",
        "- `websites/socials`：网址和社交账号链接，不含网站正文、帖子、评论或点赞数。\n",
        "- `addresses/phones/emails`：地址与联系字段；未在文档展示具体联系方式。\n",
        "- `sources[]`：来源、许可、属性路径、记录 ID、更新时间、来源置信度等；feature 级 version 与 source 级 version 分列。\n",
        "- 本快照没有评分、评论正文、营业时间表、真实入口、楼层、可直接确认的街面氛围字段。\n",
        "- 字段缺失、显式 null、空数组/对象、有效值的详细类型/出现情况可从 fields.json 区分，不默认它们具有相同语义。\n"]
    text = "".join(lines)
    (ROOT / "docs/POI_FIELD_INVENTORY_2026-11-17.md").write_text(text)
    print(json.dumps({"raw_POIs": n_raw, "retained_POIs": n_retained, "field_paths": len(serial),
                      "taxonomy_paths": len(categories), "max_depth": max(examples)}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/poi_field_inventory_2026-11-17")
    main(parser.parse_args().output)

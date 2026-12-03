#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
LabelMe JSON 多边形标注去重工具

依赖：
    pip install shapely

用法：
    python json_polygon_nms.py /path/to/json_folder
    python json_polygon_nms.py /path/to/json_folder --threshold 0.70
    python json_polygon_nms.py /path/to/json_folder --no-recursive

规则：
    按 label 分类；大多边形覆盖小多边形的比例 =
    intersection_area / smaller_polygon_area。
    比例达到阈值时删除小多边形。
    原始 JSON 备份到输入目录/origin_json，修改结果写回原位置。
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

try:
    from shapely.geometry import Polygon, box
except ImportError:
    print("[ERROR] 请先安装依赖：pip install shapely")
    sys.exit(1)


def shape_to_geometry(shape):
    """支持 polygon 和 rectangle；其他 shape_type 不参与去重。"""
    shape_type = str(shape.get("shape_type", "polygon")).lower()
    points = shape.get("points", [])

    try:
        if shape_type == "rectangle":
            if len(points) < 2:
                return None
            x1, y1 = map(float, points[0][:2])
            x2, y2 = map(float, points[1][:2])
            min_x, max_x = sorted((x1, x2))
            min_y, max_y = sorted((y1, y2))
            if max_x <= min_x or max_y <= min_y:
                return None
            geom = box(min_x, min_y, max_x, max_y)

        elif shape_type == "polygon":
            if len(points) < 3:
                return None
            coords = [(float(p[0]), float(p[1])) for p in points]
            geom = Polygon(coords)

        else:
            return None

        if not geom.is_valid:
            geom = geom.buffer(0)

        if geom.is_empty or geom.area <= 0:
            return None
        return geom

    except (TypeError, ValueError, IndexError, KeyError):
        return None


def coverage_of_small(large_geom, small_geom):
    """交集面积 / 小区域面积。"""
    if small_geom.area <= 0:
        return 0.0
    try:
        return large_geom.intersection(small_geom).area / small_geom.area
    except Exception:
        return 0.0


def deduplicate_shapes(shapes, threshold):
    """按类别执行面积优先 NMS，返回保留列表及删除详情。"""
    groups = {}
    keep_indices = set()
    removed = []

    for index, shape in enumerate(shapes):
        if not isinstance(shape, dict):
            keep_indices.add(index)
            continue

        geom = shape_to_geometry(shape)
        if geom is None:
            keep_indices.add(index)
            continue

        label = shape.get("label", "")
        groups.setdefault(label, []).append({
            "index": index,
            "geometry": geom,
            "area": geom.area,
        })

    for label, items in groups.items():
        # 面积降序；相同面积时保持原始顺序。
        items.sort(key=lambda x: (-x["area"], x["index"]))
        kept = []

        for item in items:
            suppressor = None
            suppress_coverage = 0.0

            for larger in kept:
                coverage = coverage_of_small(
                    larger["geometry"], item["geometry"]
                )
                if coverage >= threshold:
                    suppressor = larger
                    suppress_coverage = coverage
                    break

            if suppressor is None:
                kept.append(item)
                keep_indices.add(item["index"])
            else:
                removed.append({
                    "label": label,
                    "removed_index": item["index"],
                    "kept_index": suppressor["index"],
                    "coverage": suppress_coverage,
                })

    # 保留原始顺序；无效或不支持的 shape 也会保留。
    result = [
        shape for i, shape in enumerate(shapes)
        if i in keep_indices
    ]
    return result, removed


def atomic_write_json(path, data):
    """临时文件写入后原子替换，降低中断造成 JSON 损坏的风险。"""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="\n",
                dir=str(path.parent),
                suffix=".tmp",
                delete=False,
        ) as f:
            temp_path = Path(f.name)
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(str(temp_path), str(path))
    except Exception:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
        raise


def process_json(json_path, root_dir, backup_dir, threshold, overwrite_backup):
    relative = json_path.relative_to(root_dir)
    backup_path = backup_dir / relative
    backup_path.parent.mkdir(parents=True, exist_ok=True)

    # 已存在的备份默认不覆盖，防止重复运行时覆盖真正的原始文件。
    if overwrite_backup or not backup_path.exists():
        shutil.copy2(str(json_path), str(backup_path))
        backup_status = "created"
    else:
        backup_status = "already_exists"

    with json_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("shapes"), list):
        raise ValueError("JSON 根节点格式错误，或缺少 shapes 数组")

    old_shapes = data["shapes"]
    new_shapes, removed = deduplicate_shapes(old_shapes, threshold)

    data["shapes"] = new_shapes
    if removed:
        atomic_write_json(json_path, data)

    return len(old_shapes), len(new_shapes), removed, backup_status


def main():
    input_json_dir = "/data/database/aws_origin_sample/sam3_glassobstacle_train_dataset/filtered_dataset/images"

    parser = argparse.ArgumentParser(
        description="LabelMe JSON polygon NMS 去重工具"
    )
    parser.add_argument(
        "input_dir",
        nargs="?",
        default=input_json_dir,
        help="JSON 标注文件夹"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.70,
        help="大区域覆盖小区域的阈值，默认 0.70"
    )
    parser.add_argument(
        "--no-recursive", action="store_true",
        help="只处理当前目录，不递归子目录"
    )
    parser.add_argument(
        "--overwrite-backup", action="store_true",
        help="覆盖 origin_json 中已有的备份文件"
    )
    args = parser.parse_args()

    root_dir = Path(args.input_dir).expanduser().resolve()
    if not root_dir.is_dir():
        print("[ERROR] 输入目录不存在：{}".format(root_dir))
        return 1
    if not 0 < args.threshold <= 1:
        print("[ERROR] threshold 必须在 (0, 1] 范围内")
        return 1

    backup_dir = root_dir / "origin_json"
    backup_dir.mkdir(parents=True, exist_ok=True)

    if args.no_recursive:
        files = sorted(p for p in root_dir.glob("*.json") if p.is_file())
    else:
        files = sorted(
            p for p in root_dir.rglob("*.json")
            if p.is_file() and backup_dir not in p.parents
        )

    print("=" * 68)
    print("LabelMe JSON Polygon NMS")
    print("输入目录：{}".format(root_dir))
    print("备份目录：{}".format(backup_dir))
    print("覆盖阈值：{:.2f}".format(args.threshold))
    print("JSON 数量：{}".format(len(files)))
    print("=" * 68)

    total_before = total_after = total_removed = 0
    success = errors = 0

    for i, path in enumerate(files, 1):
        print("\n[{}/{}] {}".format(i, len(files), path.relative_to(root_dir)))
        try:
            before, after, removed, backup_status = process_json(
                path, root_dir, backup_dir, args.threshold,
                args.overwrite_backup
            )
            success += 1
            total_before += before
            total_after += after
            total_removed += len(removed)

            print("  shapes: {} -> {}, removed: {}".format(
                before, after, len(removed)
            ))
            print("  backup: {}".format(backup_status))

            for item in removed:
                print(
                    "  [REMOVE] label={!r}, shape[{}] suppressed by "
                    "shape[{}], coverage={:.2%}".format(
                        item["label"],
                        item["removed_index"],
                        item["kept_index"],
                        item["coverage"],
                    )
                )
        except Exception as exc:
            errors += 1
            print("  [ERROR] {}".format(exc))

    print("\n" + "=" * 68)
    print("处理完成")
    print("成功文件：{}".format(success))
    print("失败文件：{}".format(errors))
    print("原始实例数：{}".format(total_before))
    print("保留实例数：{}".format(total_after))
    print("删除实例数：{}".format(total_removed))
    print("原始备份：{}".format(backup_dir))
    print("=" * 68)

    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())

# 处理玻璃障碍物检测数据集时，发现标注中存在大量重复的多边形标注，尤其是同一类别的标注之间。为了提高数据集的质量和训练效果，需要对这些重复的多边形进行去重处理。

# python json_polygon_nms.py  /data/database/aws_origin_sample/sam3_glassobstacle_train_dataset/filtered_dataset/images
# # 处理线材检测数据集时，也发现了类似的问题，因此同样需要对线材的多边形标注进行去重处理。
# python json_polygon_nms.py  /data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered

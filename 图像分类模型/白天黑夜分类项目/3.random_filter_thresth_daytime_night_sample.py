import csv
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

# ============================================================
# 配置区域（按你当前提供的路径和抽样数量保留）
# ============================================================

SOURCE_IMAGE_DIR = Path(
    "/data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases"
)

CLASSIFICATION_TXT = Path(
    "/data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases/wait_Awaiting_manual_reviewwen_period_predictions.txt"
)

OUTPUT_DIR = Path("/data/robot_data/period_sampled/carpet_detection_date20261216")

SAMPLE_COUNTS = {
    "day": 6000,
    "night": 250,
}

# day 低置信度优先抽样阈值
DAY_LOW_CONF_THRESHOLD = 0.82

# 是否只保留分类成功的记录
ONLY_SUCCESSFUL = True
SUCCESS_STATUS = {
    "success", "ok", "complete", "completed", "true", "1",
}

# 只清空这些类别的 JSON 标注；day 默认保留，night 清空
CLEAR_ANNOTATION_CATEGORIES = {"night"}
CLEAR_RELATIONS = True

IMAGE_PATH_COLUMNS = {
    "image_path", "image", "path", "filepath", "file_path",
    "filename", "file_name", "img_path", "imagefile",
}
CLASS_COLUMNS = {
    "period", "class", "label", "pred_class", "prediction",
    "predicted_class", "category", "predicted_period",
}
CONFIDENCE_COLUMNS = {
    "confidence", "probability", "prob", "score", "conf",
    "pred_confidence", "class_probability", "period_confidence",
}
STATUS_COLUMNS = {"status", "result", "state"}

# 无表头文件时的列索引：图像路径、类别、置信度、状态
NO_HEADER_IMAGE_PATH_INDEX = 0
NO_HEADER_CLASS_INDEX = 1
NO_HEADER_CONFIDENCE_INDEX = 2
NO_HEADER_STATUS_INDEX = 3

RANDOM_SEED = 20261203
OVERWRITE_OUTPUT_DIR = True


# ============================================================
# 基础工具
# ============================================================


def normalize_name(value):
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def normalize_class(value):
    return str(value).strip().lower()


def parse_float(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.endswith("%"):
        try:
            return float(value[:-1]) / 100.0
        except ValueError:
            return None
    try:
        result = float(value)
    except ValueError:
        return None
    if 1.0 < result <= 100.0:
        result /= 100.0
    return result


def find_column(header, candidate_names):
    normalized_header = [normalize_name(x) for x in header]
    # 用表头实际顺序匹配，避免 set 遍历顺序影响识别
    for index, name in enumerate(normalized_header):
        if name in candidate_names:
            return index
    return None


def resolve_image_path(value):
    """兼容绝对路径、相对根目录路径、包含根目录名的相对路径及纯文件名。"""
    raw = str(value).strip().strip('"').strip("'")
    raw = raw.replace("\\", "/")
    path = Path(raw)

    if path.is_absolute():
        candidates = [path]
    else:
        candidates = [
            SOURCE_IMAGE_DIR / path,
            SOURCE_IMAGE_DIR.parent / path,
            SOURCE_IMAGE_DIR / path.name,
        ]

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    # 若 TXT 使用绝对路径但运行平台路径前缀不同，尝试从根目录内相对部分拼接。
    parts = list(path.parts)
    source_name = SOURCE_IMAGE_DIR.name
    if source_name in parts:
        idx = parts.index(source_name)
        candidate = SOURCE_IMAGE_DIR.parent.joinpath(*parts[idx:])
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    # 返回最合理的候选，供诊断日志显示
    return candidates[0]


def get_relative_image_path(image_path):
    image_path = Path(image_path).resolve()
    root = SOURCE_IMAGE_DIR.resolve()
    try:
        return image_path.relative_to(root)
    except ValueError:
        # 源图像不在根目录内时，避免错误生成绝对路径；使用文件名保存
        return Path(image_path.name)


# ============================================================
# 读取分类文件
# ============================================================


def read_classification_file(txt_path):
    if not txt_path.exists():
        raise FileNotFoundError(f"分类结果文件不存在：{txt_path}")

    with open(txt_path, "r", encoding="utf-8-sig", newline="") as f:
        content = f.read()

    if not content.strip():
        raise RuntimeError("分类结果文件为空")

    lines = [line for line in content.splitlines() if line.strip()]
    first_line = lines[0]

    if "\t" in first_line:
        delimiter = "\t"
    elif "," in first_line:
        delimiter = ","
    elif ";" in first_line:
        delimiter = ";"
    else:
        delimiter = None

    if delimiter is None:
        rows = [line.strip().split() for line in lines]
    else:
        rows = list(csv.reader(lines, delimiter=delimiter))

    if not rows:
        raise RuntimeError("没有读取到有效分类记录")

    first_row = [normalize_name(x) for x in rows[0]]
    has_header = (
            any(x in IMAGE_PATH_COLUMNS for x in first_row)
            and any(x in CLASS_COLUMNS for x in first_row)
    )

    if has_header:
        header = rows[0]
        image_index = find_column(header, IMAGE_PATH_COLUMNS)
        class_index = find_column(header, CLASS_COLUMNS)
        confidence_index = find_column(header, CONFIDENCE_COLUMNS)
        status_index = find_column(header, STATUS_COLUMNS)
        data_rows = rows[1:]
        print(f"识别到表头：{header}")
    else:
        image_index = NO_HEADER_IMAGE_PATH_INDEX
        class_index = NO_HEADER_CLASS_INDEX
        confidence_index = NO_HEADER_CONFIDENCE_INDEX
        status_index = NO_HEADER_STATUS_INDEX
        data_rows = rows
        print("未识别到表头，使用无表头列索引配置。")

    if image_index is None or class_index is None:
        raise RuntimeError(
            "无法识别图像路径/类别列。请检查 TXT 表头或修改 NO_HEADER_*_INDEX。"
        )

    if confidence_index is None:
        print("[警告] 未识别置信度列：day 记录将因置信度缺失转入 night 候选。")
    if status_index is None:
        print("[提示] 未识别状态列，将把每条记录视为成功记录。")

    records = defaultdict(list)
    total_rows = 0
    invalid_rows = 0
    filtered_status_rows = 0

    for line_number, row in enumerate(data_rows, start=2 if has_header else 1):
        total_rows += 1
        try:
            image_value = row[image_index]
            class_value = row[class_index]
            confidence_value = row[confidence_index] if confidence_index is not None else None
            status_value = row[status_index] if status_index is not None else "success"
        except IndexError:
            invalid_rows += 1
            print(f"[无效行] 第 {line_number} 行列数不足：{row}")
            continue

        image_value = str(image_value).strip()
        class_value = normalize_class(class_value)
        status_value = str(status_value).strip().lower()

        if not image_value or class_value not in SAMPLE_COUNTS:
            invalid_rows += 1
            continue

        if ONLY_SUCCESSFUL and status_value not in SUCCESS_STATUS:
            filtered_status_rows += 1
            continue

        image_path = resolve_image_path(image_value)
        confidence = parse_float(confidence_value)

        records[class_value].append({
            "image_path": image_path,
            "class": class_value,
            "confidence": confidence,
            "status": status_value,
            "raw_path": image_value,
            "line_number": line_number,
        })

    print("\n" + "=" * 60)
    print("分类结果读取统计")
    print(f"数据行：{total_rows}")
    print(f"无效/非目标类别行：{invalid_rows}")
    print(f"状态过滤行：{filtered_status_rows}")
    for class_name in SAMPLE_COUNTS:
        class_items = records.get(class_name, [])
        exists_count = sum(item["image_path"].is_file() for item in class_items)
        print(
            f"{class_name}: 分类记录={len(class_items)}, "
            f"源图像存在={exists_count}, 源图像缺失={len(class_items) - exists_count}"
        )
    print("=" * 60 + "\n")
    return records


# ============================================================
# 抽样
# ============================================================


def sample_day_images(day_records, sample_count):
    """仅从达到 day 置信度阈值的 day 记录中随机抽取，不补足。"""
    if sample_count <= 0 or not day_records:
        return []

    actual_count = min(sample_count, len(day_records))
    selected = random.sample(day_records, actual_count)

    print("[day 抽样]")
    print(f"day 高置信度候选：{len(day_records)}")
    print(f"目标抽样数量：{sample_count}")
    print(f"实际抽样数量：{len(selected)}")
    if len(selected) < sample_count:
        print(
            f"[提示] day 候选不足：目标={sample_count}，"
            f"实际={len(selected)}；不从其他样本补足。"
        )

    return selected


def sample_category(records, sample_count):
    if sample_count <= 0:
        return []
    return random.sample(records, min(sample_count, len(records)))


# ============================================================
# JSON 标注处理
# ============================================================


def clear_json_annotation(json_path):
    if not json_path.is_file():
        return False
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["shapes"] = []
        data["flags"] = {}
        if CLEAR_RELATIONS:
            data["relations"] = []
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return True
    except Exception as exc:
        print(f"[JSON 清空失败] {json_path}: {exc}")
        return False


# ============================================================
# 复制
# ============================================================


def copy_sample(record, output_category_dir):
    source_image = record["image_path"]

    if not source_image.is_file():
        print(
            f"[复制失败：源图像不存在] 类别={record['class']}\n"
            f"TXT原始路径={record.get('raw_path', '')}\n"
            f"解析路径={source_image}\n"
            f"TXT行号={record.get('line_number', '')}"
        )
        return None

    relative_path = get_relative_image_path(source_image)
    target_image = output_category_dir / relative_path
    target_image.parent.mkdir(parents=True, exist_ok=True)

    try:
        shutil.copy2(source_image, target_image)
    except Exception as exc:
        print(f"[图像复制异常] {source_image} -> {target_image}: {exc}")
        return None

    source_json = source_image.with_suffix(".json")
    target_json = target_image.with_suffix(".json")
    json_exists = source_json.is_file()
    annotation_cleared = False

    if json_exists:
        target_json.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(source_json, target_json)
        except Exception as exc:
            print(f"[JSON 复制异常] {source_json} -> {target_json}: {exc}")
        else:
            if record["class"] in CLEAR_ANNOTATION_CATEGORIES:
                annotation_cleared = clear_json_annotation(target_json)

    if not target_image.is_file():
        print(f"[复制后检查失败] 目标文件不存在：{target_image}")
        return None

    return {
        "image_path": str(source_image),
        "json_path": str(source_json) if json_exists else "",
        "output_image_path": str(target_image),
        "output_json_path": str(target_json) if json_exists else "",
        "class": record["class"],
        "confidence": record["confidence"],
        "annotation_cleared": annotation_cleared,
    }


# ============================================================
# 清单
# ============================================================


def write_manifest(results):
    manifest_path = OUTPUT_DIR / "sample_manifest.txt"
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow([
            "class", "confidence", "annotation_cleared",
            "source_image", "source_json", "output_image", "output_json",
        ])
        for item in results:
            writer.writerow([
                item["class"],
                "" if item["confidence"] is None else item["confidence"],
                item["annotation_cleared"],
                item["image_path"],
                item["json_path"],
                item["output_image_path"],
                item["output_json_path"],
            ])
    print(f"抽样清单：{manifest_path}")


# ============================================================
# 主程序
# ============================================================


def main():
    random.seed(RANDOM_SEED)

    print("=" * 70)
    print("Day/Night 图像抽样与复制")
    print(f"源图像目录：{SOURCE_IMAGE_DIR}")
    print(f"分类结果：{CLASSIFICATION_TXT}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"抽样数量：{SAMPLE_COUNTS}")
    print(f"day/night 置信度阈值：{DAY_LOW_CONF_THRESHOLD}")
    print(f"清空标注类别：{CLEAR_ANNOTATION_CATEGORIES}")
    print("=" * 70)

    if not SOURCE_IMAGE_DIR.is_dir():
        raise FileNotFoundError(f"源图像目录不存在：{SOURCE_IMAGE_DIR}")
    if not CLASSIFICATION_TXT.is_file():
        raise FileNotFoundError(f"分类结果文件不存在：{CLASSIFICATION_TXT}")

    if OUTPUT_DIR.exists() and OVERWRITE_OUTPUT_DIR:
        # 防止配置错误导致删除源图像目录
        if OUTPUT_DIR.resolve() == SOURCE_IMAGE_DIR.resolve():
            raise RuntimeError("输出目录不能与源图像目录相同！")
        shutil.rmtree(OUTPUT_DIR)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = read_classification_file(CLASSIFICATION_TXT)

    # 按标签和置信度重新划分抽样池：
    # day 标签且 confidence >= 阈值 -> day 候选；
    # day 标签且 confidence < 阈值（或缺失） -> 转入 night 候选。
    original_day_records = list(records.get("day", []))
    original_night_records = list(records.get("night", []))

    day_candidates = []
    reclassified_day_as_night = []

    for record in original_day_records:
        confidence = record.get("confidence")
        if confidence is not None and confidence >= DAY_LOW_CONF_THRESHOLD:
            day_candidates.append(record)
        else:
            # 复制一份记录并改为 night，确保复制到 night 目录且清空标注。
            night_record = dict(record)
            night_record["class"] = "night"
            reclassified_day_as_night.append(night_record)

    night_candidates = original_night_records + reclassified_day_as_night
    records["day"] = day_candidates
    records["night"] = night_candidates

    print("\n[Day/Night 置信度重新划分]")
    print(f"day 原始记录：{len(original_day_records)}")
    print(f"day 高置信度候选（>= {DAY_LOW_CONF_THRESHOLD}）：{len(day_candidates)}")
    print(f"day 低置信度/置信度缺失，转入 night：{len(reclassified_day_as_night)}")
    print(f"原始 night 记录：{len(original_night_records)}")
    print(f"合并后 night 候选：{len(night_candidates)}")

    all_results = []

    for class_name, sample_count in SAMPLE_COUNTS.items():
        class_records = records.get(class_name, [])
        print("\n" + "-" * 60)
        print(f"开始类别：{class_name}")
        print(f"可抽样候选数：{len(class_records)}")

        if class_name == "day":
            selected_records = sample_day_images(class_records, sample_count)
        else:
            selected_records = sample_category(class_records, sample_count)

        print(f"抽样选中：{len(selected_records)}")
        selected_existing = [r for r in selected_records if r["image_path"].is_file()]
        selected_missing = [r for r in selected_records if not r["image_path"].is_file()]
        print(f"抽样源图像存在：{len(selected_existing)}")
        print(f"抽样源图像缺失：{len(selected_missing)}")

        output_category_dir = OUTPUT_DIR / class_name
        output_category_dir.mkdir(parents=True, exist_ok=True)

        category_results = []
        for index, record in enumerate(selected_records, start=1):
            result = copy_sample(record, output_category_dir)
            if result is not None:
                category_results.append(result)
            if index % 100 == 0 or index == len(selected_records):
                print(
                    f"{class_name} 复制进度：{index}/{len(selected_records)}，"
                    f"成功={len(category_results)}"
                )

        all_results.extend(category_results)
        print(
            f"类别 {class_name} 结束：抽样={len(selected_records)}，"
            f"成功保存={len(category_results)}"
        )
        print(f"类别输出目录：{output_category_dir}")

    write_manifest(all_results)

    # 最终按类别统计实际保存文件数
    print("\n" + "=" * 70)
    print("最终保存统计")
    for class_name in SAMPLE_COUNTS:
        saved_count = sum(item["class"] == class_name for item in all_results)
        print(f"{class_name}: {saved_count} 张 -> {OUTPUT_DIR / class_name}")
    print(f"总保存：{len(all_results)} 张")
    print(f"输出目录：{OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()

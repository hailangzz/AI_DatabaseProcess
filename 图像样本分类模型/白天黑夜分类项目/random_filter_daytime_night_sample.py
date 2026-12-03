import csv
import json
import random
import shutil
from pathlib import Path


# ============================================================
# 读取分类结果
# ============================================================

def load_classification_results(classification_txt):
    """
    读取分类结果 TXT。

    预期格式为制表符分隔文件，包含表头：

    image_path    period    raw_label    confidence    status
    """

    if not classification_txt.exists():
        raise FileNotFoundError(
            f"分类结果文件不存在：{classification_txt}"
        )

    results = []

    with classification_txt.open(
            "r",
            encoding="utf-8-sig",
            newline="",
    ) as f:

        reader = csv.DictReader(f, delimiter="\t")

        required_columns = {
            IMAGE_PATH_COLUMN,
            PERIOD_COLUMN,
        }

        if not reader.fieldnames:
            raise ValueError("分类结果文件为空或缺少表头")

        missing_columns = required_columns - set(reader.fieldnames)

        if missing_columns:
            raise ValueError(
                f"分类结果文件缺少字段：{missing_columns}\n"
                f"实际字段：{reader.fieldnames}"
            )

        for row in reader:

            image_path_str = row.get(IMAGE_PATH_COLUMN, "").strip()
            period = row.get(PERIOD_COLUMN, "").strip().lower()

            if not image_path_str or not period:
                continue

            if period not in SAMPLE_COUNTS:
                continue

            status = row.get(STATUS_COLUMN, "").strip().lower()

            if (
                    ONLY_SUCCESSFUL_PREDICTIONS
                    and STATUS_COLUMN in row
                    and status != "ok"
            ):
                continue

            image_path = Path(image_path_str)

            # 分类结果中可能保存绝对路径，也可能保存相对路径
            if not image_path.is_absolute():
                image_path = SOURCE_IMAGE_DIR / image_path

            image_path = image_path.resolve()

            if not image_path.exists():
                continue

            if REQUIRE_JSON:
                json_path = image_path.with_suffix(".json")

                if not json_path.exists():
                    continue
            else:
                json_path = image_path.with_suffix(".json")

            try:
                relative_path = image_path.relative_to(
                    SOURCE_IMAGE_DIR.resolve()
                )
            except ValueError:
                raise ValueError(
                    f"图片路径不在 SOURCE_IMAGE_DIR 目录下：\n"
                    f"图片路径：{image_path}\n"
                    f"图片根目录：{SOURCE_IMAGE_DIR.resolve()}"
                )

            results.append({
                "image_path": image_path,
                "json_path": json_path,
                "relative_path": relative_path,
                "period": period,
                "status": status,
            })

    return results


# ============================================================
# 按类别构建候选样本
# ============================================================

def build_candidates(classification_results):
    """
    按 day / night 等分类建立候选样本列表。
    同一张图片只保留一次。
    """

    candidates = {
        category: []
        for category in SAMPLE_COUNTS
    }

    seen = {
        category: set()
        for category in SAMPLE_COUNTS
    }

    for sample in classification_results:

        period = sample["period"]
        image_path = sample["image_path"]

        if period not in candidates:
            continue

        image_key = str(image_path)

        if image_key in seen[period]:
            continue

        seen[period].add(image_key)

        candidates[period].append(sample)

    return candidates


# ============================================================
# 清空 X-AnyLabeling JSON 标注
# ============================================================

def clear_xanylabeling_annotation(
        source_json,
        destination_json,
        image_name,
):
    """
    清空 X-AnyLabeling JSON 中的 shapes。

    保留其他 JSON 元数据，例如：
    - version
    - imageWidth
    - imageHeight
    - imageData

    清空：
    - shapes
    - flags
    - relations（如果存在）

    imagePath 更新为输出图片的文件名。
    """

    if not source_json.exists():
        raise FileNotFoundError(
            f"JSON 标注文件不存在：{source_json}"
        )

    with source_json.open(
            "r",
            encoding="utf-8",
    ) as f:
        data = json.load(f)

    # 清空目标标注
    data["shapes"] = []

    # 清空图像级 flags
    data["flags"] = {}

    # 如果存在 relations，也清空
    if "relations" in data:
        data["relations"] = []

    # 更新为输出图片文件名
    data["imagePath"] = image_name

    destination_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with destination_json.open(
            "w",
            encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2,
        )


# ============================================================
# 复制图片和 JSON
# ============================================================

def copy_sample(sample, period):
    """
    复制单个抽样样本。

    核心逻辑：

    如果 period 在 CLEAR_ANNOTATION_CATEGORIES 中：
        清空该分类 JSON 标注。

    否则：
        原样复制 JSON 标注。
    """

    source_image = sample["image_path"]
    source_json = sample["json_path"]
    relative_path = sample["relative_path"]

    # 输出目录按分类划分
    destination_image = (
            OUTPUT_DIR
            / period
            / relative_path
    )

    destination_json = destination_image.with_suffix(".json")

    destination_image.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 复制图片
    shutil.copy2(
        source_image,
        destination_image,
    )

    # 只对指定分类清空标注
    if period in CLEAR_ANNOTATION_CATEGORIES:

        if source_json.exists():

            clear_xanylabeling_annotation(
                source_json=source_json,
                destination_json=destination_json,
                image_name=destination_image.name,
            )

        elif REQUIRE_JSON:

            raise FileNotFoundError(
                f"JSON 标注文件不存在：{source_json}"
            )

    else:

        # 未指定清空的分类，JSON 原样复制
        if source_json.exists():

            shutil.copy2(
                source_json,
                destination_json,
            )

        elif REQUIRE_JSON:

            raise FileNotFoundError(
                f"JSON 标注文件不存在：{source_json}"
            )

    return destination_image, destination_json


# ============================================================
# 保存抽样清单
# ============================================================

def save_manifest(manifest, output_dir):
    """
    保存抽样清单，记录分类、原始路径和输出路径。
    """

    manifest_path = output_dir / "sample_manifest.txt"

    with manifest_path.open(
            "w",
            encoding="utf-8",
            newline="",
    ) as f:
        writer = csv.writer(
            f,
            delimiter="\t",
        )

        writer.writerow([
            "period",
            "source_image",
            "source_json",
            "destination_image",
            "destination_json",
            "annotation_cleared",
        ])

        for item in manifest:
            writer.writerow([
                item["period"],
                str(item["source_image"]),
                str(item["source_json"]),
                str(item["destination_image"]),
                str(item["destination_json"]),
                item["annotation_cleared"],
            ])

    print(f"\n抽样清单已保存：{manifest_path}")


# ============================================================
# 主流程
# ============================================================

def main():
    random.seed(RANDOM_SEED)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("按分类抽取图片样本")
    print("=" * 60)

    print(f"图片根目录：{SOURCE_IMAGE_DIR}")
    print(f"分类结果：{CLASSIFICATION_TXT}")
    print(f"输出目录：{OUTPUT_DIR}")
    print(f"抽样数量：{SAMPLE_COUNTS}")
    print(
        f"需要清空标注的类别："
        f"{CLEAR_ANNOTATION_CATEGORIES}"
    )

    # 读取分类结果
    classification_results = load_classification_results(
        CLASSIFICATION_TXT
    )

    print(
        f"\n有效分类结果数量："
        f"{len(classification_results)}"
    )

    # 按类别构建候选列表
    candidates = build_candidates(
        classification_results
    )

    manifest = []

    total_sampled = 0

    # 分类别抽样
    for period, sample_count in SAMPLE_COUNTS.items():

        period_candidates = candidates.get(
            period,
            [],
        )

        available_count = len(period_candidates)

        print("\n" + "-" * 60)
        print(f"分类：{period}")
        print(f"候选样本数量：{available_count}")
        print(f"计划抽取数量：{sample_count}")

        if available_count == 0:
            print(f"警告：分类 {period} 没有可用样本")
            continue

        actual_sample_count = min(
            sample_count,
            available_count,
        )

        if actual_sample_count < sample_count:
            print(
                f"警告：候选样本不足，"
                f"实际抽取 {actual_sample_count} 张"
            )

        # 不重复随机抽样
        sampled = random.sample(
            period_candidates,
            actual_sample_count,
        )

        print(f"开始复制 {period} 样本...")

        for index, sample in enumerate(
                sampled,
                start=1,
        ):

            destination_image, destination_json = copy_sample(
                sample=sample,
                period=period,
            )

            annotation_cleared = (
                    period in CLEAR_ANNOTATION_CATEGORIES
            )

            manifest.append({
                "period": period,
                "source_image": sample["image_path"],
                "source_json": sample["json_path"],
                "destination_image": destination_image,
                "destination_json": destination_json,
                "annotation_cleared": annotation_cleared,
            })

            if index % 100 == 0 or index == actual_sample_count:
                print(
                    f"\r进度：{index}/{actual_sample_count}",
                    end="",
                    flush=True,
                )

        print()
        print(f"分类 {period} 抽取完成")

        total_sampled += actual_sample_count

    # 保存抽样清单
    save_manifest(
        manifest=manifest,
        output_dir=OUTPUT_DIR,
    )

    print("\n" + "=" * 60)
    print("抽样完成")
    print("=" * 60)
    print(f"实际抽取总数量：{total_sampled}")

    for period in SAMPLE_COUNTS:
        period_count = sum(
            1
            for item in manifest
            if item["period"] == period
        )

        print(
            f"{period}：{period_count} 张"
        )

    print(
        "\n标注清空规则："
        f"{CLEAR_ANNOTATION_CATEGORIES}"
    )

    print(f"输出目录：{OUTPUT_DIR}")


# ============================================================
# 配置
# ============================================================

# 原始图片根目录
SOURCE_IMAGE_DIR = Path(
    "/data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered")

# 图片分类模型输出的分类结果
CLASSIFICATION_TXT = Path(
    "/data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered_period_predictions.txt")

# 抽样结果输出目录
OUTPUT_DIR = Path("/data/robot_data/period_sampled")

# # 每个分类需要抽取的图片数量
# SAMPLE_COUNTS = {
#     "day": 5781,
#     "night": 1000,
# }
#
# # 指定哪些分类的 JSON 标注需要清空
# # 例如：只清空 night，day 的 JSON 保留原始标注
# CLEAR_ANNOTATION_CATEGORIES = {
#     "night",
# }

# 每个分类需要抽取的图片数量
SAMPLE_COUNTS = {
    "day": 5596,
    "unknown": 1200,
}

# 指定哪些分类的 JSON 标注需要清空
# 例如：只清空 night，day 的 JSON 保留原始标注
CLEAR_ANNOTATION_CATEGORIES = {
    "unknown",
}

# 是否只抽取分类成功的样本
ONLY_SUCCESSFUL_PREDICTIONS = True

# 随机种子，方便复现抽样结果
RANDOM_SEED = 20261203

# 是否要求图片对应的 JSON 文件存在
REQUIRE_JSON = True

# 分类结果中需要读取的字段
IMAGE_PATH_COLUMN = "image_path"
PERIOD_COLUMN = "period"
STATUS_COLUMN = "status"

if __name__ == "__main__":
    main()

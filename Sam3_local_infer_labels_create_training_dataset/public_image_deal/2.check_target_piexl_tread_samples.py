# !/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
YOLO-Segmentation 训练集样本筛选工具

功能：
1. 支持动态读取不同尺寸的原始图片
2. 读取 YOLO Segmentation Label
3. 指定 MARK_CLASS_ID
4. 根据目标外接矩形宽高进行筛选
5. 对 MARK_CLASS_ID 执行 Polygon NMS
6. 使用 OpenCV approxPolyDP 简化 Polygon 轮廓
7. 保留原始空标注文件及其对应图片
8. 其他类别标注保持原样
9. 保证 images / labels 一一对应
10. 不修改原始图片和 Label
"""

# ============================================================
# Imports
# ============================================================

import shutil
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon
from tqdm import tqdm

# ============================================================
# 基础配置
# ============================================================

OVERWRITE_EXISTING = False

IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

# ============================================================
# Polygon NMS 参数
# ============================================================

NMS_IOU_THRESHOLD = 0.70

SMALL_MARK_COVERAGE_THRESHOLD = 0.80


# ============================================================
# 创建输出目录
# ============================================================

def create_output_dirs():
    output_images_dir = OUTPUT_DIR / "images"
    output_labels_dir = OUTPUT_DIR / "labels"

    output_images_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_labels_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return output_images_dir, output_labels_dir


# ============================================================
# 获取图片路径
# ============================================================

def build_image_mapping():
    image_mapping = {}

    if not IMAGES_DIR.exists():
        raise FileNotFoundError(
            f"Images 目录不存在：{IMAGES_DIR}"
        )

    for image_path in IMAGES_DIR.iterdir():

        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        stem = image_path.stem

        if stem in image_mapping:
            continue

        image_mapping[stem] = image_path

    return image_mapping


# ============================================================
# 动态获取图片尺寸
# ============================================================

def get_image_size(image_path):
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(
            f"无法读取图片：{image_path}"
        )

    image_height, image_width = image.shape[:2]

    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"图片尺寸异常：{image_path}"
        )

    return image_width, image_height


# ============================================================
# 解析 YOLO Segmentation Label
# ============================================================

def parse_yolo_segmentation_line(line):
    parts = line.strip().split()

    if len(parts) < 7:
        return None

    try:
        class_id = int(parts[0])
    except ValueError:
        return None

    coordinate_values = []

    try:
        for value in parts[1:]:
            coordinate_values.append(float(value))
    except ValueError:
        return None

    if len(coordinate_values) % 2 != 0:
        return None

    if len(coordinate_values) < 6:
        return None

    points = []

    for i in range(0, len(coordinate_values), 2):
        x = coordinate_values[i]
        y = coordinate_values[i + 1]

        points.append((x, y))

    return class_id, points


# ============================================================
# 计算 Polygon BBox
# ============================================================

def calculate_polygon_bbox(
        points,
        image_width,
        image_height,
):
    x_values = [p[0] for p in points]
    y_values = [p[1] for p in points]

    x_min = min(x_values)
    x_max = max(x_values)

    y_min = min(y_values)
    y_max = max(y_values)

    x_min_px = x_min * image_width
    x_max_px = x_max * image_width

    y_min_px = y_min * image_height
    y_max_px = y_max * image_height

    width_px = x_max_px - x_min_px
    height_px = y_max_px - y_min_px

    return (
        x_min_px,
        y_min_px,
        x_max_px,
        y_max_px,
        width_px,
        height_px,
    )


# ============================================================
# 创建 Shapely Polygon
# ============================================================

def create_polygon(points):
    try:

        polygon = Polygon(points)

        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        if polygon.is_empty:
            return None

        if polygon.area <= 0:
            return None

        return polygon

    except Exception:
        return None


# ============================================================
# 基于像素距离压缩 Polygon 边界点
# ============================================================

def compress_polygon_points_by_radius(
        points,
        image_width,
        image_height,
        min_distance_px,
):
    """
    根据像素距离压缩 Polygon 边界点。

    规则：
    1. 将归一化坐标转换为原图像素坐标。
    2. 选择距离点集中心较远的点作为遍历起点。
    3. 沿 Polygon 边界遍历，只保留与上一个保留点
       距离 >= min_distance_px 的点。
    4. 检查 Polygon 首尾连接处，避免首尾点过于密集。
    5. 如果压缩后不足 3 个点，则返回原始点。

    注意：
    这是基于相邻保留点距离的稀疏化，不是对所有点
    两两计算距离，也不会改变点的边界顺序。
    """

    if min_distance_px <= 0 or len(points) <= 3:
        return points

    try:
        # ====================================================
        # 1. 转换为原图像素坐标
        # ====================================================

        pixel_points = np.array(
            [
                [
                    x * image_width,
                    y * image_height,
                ]
                for x, y in points
            ],
            dtype=np.float64,
        )

        # ====================================================
        # 2. 选择遍历起点
        # ====================================================

        # 选择距离点集中心最远的点作为起点，
        # 降低 Polygon 首尾连接位置对压缩结果的影响。

        center = np.mean(
            pixel_points,
            axis=0,
        )

        distances_to_center = np.linalg.norm(
            pixel_points - center,
            axis=1,
        )

        start_index = int(
            np.argmax(distances_to_center)
        )

        # 按照原始 Polygon 顺序循环排列
        ordered_points = np.roll(
            pixel_points,
            -start_index,
            axis=0,
        )

        # ====================================================
        # 3. 根据最小像素距离进行压缩
        # ====================================================

        compressed_points = [
            ordered_points[0]
        ]

        for current_point in ordered_points[1:]:

            last_point = compressed_points[-1]

            distance = np.linalg.norm(
                current_point - last_point
            )

            if distance >= min_distance_px:
                compressed_points.append(
                    current_point
                )

        # ====================================================
        # 4. 处理 Polygon 首尾连接位置
        # ====================================================

        # 最后一个保留点与第一个保留点也需要满足最小距离。
        # 如果距离过近，优先删除最后一个点。

        while len(compressed_points) > 3:

            closing_distance = np.linalg.norm(
                compressed_points[-1]
                - compressed_points[0]
            )

            if closing_distance >= min_distance_px:
                break

            compressed_points.pop()

        # ====================================================
        # 5. 检查有效点数
        # ====================================================

        if len(compressed_points) < 3:
            return points

        # ====================================================
        # 6. 转换回 YOLO 归一化坐标
        # ====================================================

        compressed_normalized_points = []

        for x, y in compressed_points:
            compressed_normalized_points.append(
                (
                    float(x / image_width),
                    float(y / image_height),
                )
            )

        return compressed_normalized_points

    except Exception:
        return points


# ============================================================
# Polygon 轮廓简化
# ============================================================

# ============================================================
# Polygon 轮廓简化
# ============================================================

def simplify_polygon_points(
        points,
        image_width,
        image_height,
):
    """
    Polygon 轮廓处理流程：

    1. 基于像素距离压缩过于密集的边界点
    2. 使用 OpenCV approxPolyDP 进一步简化
    3. 检查简化后的 Polygon 是否有效
    4. 检查简化前后的面积变化
    5. 如果简化不合理，保留原始轮廓

    返回：
        simplified_points
        original_point_count
        simplified_point_count
    """

    original_point_count = len(points)

    if original_point_count <= 3:
        return (
            points,
            original_point_count,
            original_point_count,
        )

    try:

        # ====================================================
        # 1. 基于像素距离压缩边界点
        # ====================================================

        compressed_points = compress_polygon_points_by_radius(
            points,
            image_width,
            image_height,
            MARK_POINT_MIN_DISTANCE_PX,
        )

        if len(compressed_points) < 3:
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # ====================================================
        # 2. 转换成原始图片的像素坐标
        # ====================================================

        pixel_points = np.array(
            [
                [
                    x * image_width,
                    y * image_height,
                ]
                for x, y in compressed_points
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)

        # ====================================================
        # 3. 计算轮廓周长
        # ====================================================

        perimeter = cv2.arcLength(
            pixel_points,
            True,
        )

        if perimeter <= 0:
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # ====================================================
        # 4. 计算 approxPolyDP 简化精度
        # ====================================================

        epsilon = max(
            perimeter * POLYGON_SIMPLIFY_EPSILON_RATIO,
            0.1,
        )

        # ====================================================
        # 5. OpenCV 轮廓简化
        # ====================================================

        approx = cv2.approxPolyDP(
            pixel_points,
            epsilon,
            True,
        )

        simplified_pixel_points = approx.reshape(-1, 2)

        simplified_point_count = len(
            simplified_pixel_points
        )

        if simplified_point_count < 3:
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # 没有减少点数，不需要替换
        if simplified_point_count >= original_point_count:
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # ====================================================
        # 6. 检查简化后的 Polygon 有效性
        # ====================================================

        simplified_polygon = Polygon(
            simplified_pixel_points
        )

        if (
                simplified_polygon.is_empty
                or not simplified_polygon.is_valid
                or simplified_polygon.area <= 0
        ):
            return (
                points,
                original_point_count,
                original_point_count,
            )

        original_pixel_points = np.array(
            [
                [
                    x * image_width,
                    y * image_height,
                ]
                for x, y in points
            ],
            dtype=np.float32,
        )

        original_polygon = Polygon(
            original_pixel_points
        )

        if (
                original_polygon.is_empty
                or not original_polygon.is_valid
                or original_polygon.area <= 0
        ):
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # ====================================================
        # 7. 检查简化前后的面积变化
        # ====================================================

        area_difference_ratio = (
                abs(
                    original_polygon.area
                    - simplified_polygon.area
                )
                / original_polygon.area
        )

        if (
                area_difference_ratio
                > POLYGON_MAX_AREA_CHANGE_RATIO
        ):
            return (
                points,
                original_point_count,
                original_point_count,
            )

        # ====================================================
        # 8. 转换回 YOLO 归一化坐标
        # ====================================================

        simplified_points = []

        for x, y in simplified_pixel_points:
            normalized_x = float(
                x / image_width
            )

            normalized_y = float(
                y / image_height
            )

            simplified_points.append(
                (
                    normalized_x,
                    normalized_y,
                )
            )

        return (
            simplified_points,
            original_point_count,
            simplified_point_count,
        )

    except Exception:

        return (
            points,
            original_point_count,
            original_point_count,
        )


# ============================================================
# 生成 YOLO Segmentation Label
# ============================================================

def format_yolo_segmentation_line(
        class_id,
        points,
):
    values = [str(class_id)]

    for x, y in points:
        values.append(
            f"{x:.8f}"
        )

        values.append(
            f"{y:.8f}"
        )

    return " ".join(values) + "\n"


# ============================================================
# Polygon NMS
# ============================================================

def polygon_nms(mark_records):
    if len(mark_records) <= 1:
        return mark_records

    sorted_records = sorted(
        mark_records,
        key=lambda item: item["area"],
        reverse=True,
    )

    keep_records = []

    for current in sorted_records:

        current_polygon = current["polygon"]
        current_area = current["area"]

        should_remove = False

        for kept in keep_records:

            kept_polygon = kept["polygon"]
            kept_area = kept["area"]

            try:

                intersection_area = (
                    current_polygon
                    .intersection(kept_polygon)
                    .area
                )

            except Exception:
                continue

            if intersection_area <= 0:
                continue

            union_area = (
                    current_area
                    + kept_area
                    - intersection_area
            )

            if union_area <= 0:
                continue

            iou = (
                    intersection_area
                    / union_area
            )

            small_mark_coverage = (
                    intersection_area
                    / current_area
            )

            if (
                    iou >= NMS_IOU_THRESHOLD
                    or
                    small_mark_coverage
                    >= SMALL_MARK_COVERAGE_THRESHOLD
            ):
                should_remove = True
                break

        if not should_remove:
            keep_records.append(current)

    return keep_records


# ============================================================
# 对 Label 执行 NMS + 轮廓简化
# ============================================================

def nms_label(
        label_path,
        image_width,
        image_height,
):
    """
    只对 MARK_CLASS_ID 执行：

    1. 单条 Polygon 边界点数量过滤
    2. Polygon NMS
    3. Polygon 轮廓简化

    其他类别标注原样保留。

    返回：
        filtered_lines
        removed_count
        point_removed_count
        original_points_count
        simplified_points_count
    """

    try:
        with label_path.open(
                "r",
                encoding="utf-8",
        ) as f:
            lines = f.readlines()

    except Exception:
        return None

    mark_records = []

    # 新增：因边界点数量超限而删除的目标数量
    point_removed_count = 0

    # ========================================================
    # 1. 解析所有标注
    # ========================================================

    for line_index, line in enumerate(lines):

        stripped_line = line.strip()

        if not stripped_line:
            continue

        result = parse_yolo_segmentation_line(
            stripped_line
        )

        if result is None:
            continue

        class_id, points = result

        if class_id != MARK_CLASS_ID:
            continue

        # ====================================================
        # 先进行像素半径压缩
        # ====================================================

        compressed_points = compress_polygon_points_by_radius(
            points,
            image_width,
            image_height,
            MARK_POINT_MIN_DISTANCE_PX,
        )

        # ====================================================
        # 再检查压缩后的点数
        # ====================================================

        if len(compressed_points) > MAX_MARK_POINTS:
            point_removed_count += 1
            continue

        # ====================================================
        # 使用压缩后的轮廓创建 Polygon，参与 NMS
        # ====================================================

        polygon = create_polygon(
            compressed_points
        )

        if polygon is None:
            continue

        mark_records.append({
            "line_index": line_index,
            "line": line,
            "points": points,
            "polygon": polygon,
            "area": polygon.area,
        })

    # ========================================================
    # 2. 执行 Polygon NMS
    # ========================================================

    keep_mark_records = polygon_nms(
        mark_records
    )

    keep_line_indices = {
        record["line_index"]
        for record in keep_mark_records
    }

    removed_count = (
            len(mark_records)
            - len(keep_mark_records)
    )

    # ========================================================
    # 3. 生成 NMS + 简化后的 Label
    # ========================================================

    filtered_lines = []

    original_points_count = 0
    simplified_points_count = 0

    for line_index, line in enumerate(lines):

        stripped_line = line.strip()

        if not stripped_line:
            continue

        result = parse_yolo_segmentation_line(
            stripped_line
        )

        # 无法解析的行保持原样
        if result is None:
            filtered_lines.append(line)
            continue

        class_id, points = result

        # ====================================================
        # 非 MARK_CLASS_ID：原样保留
        # ====================================================

        if class_id != MARK_CLASS_ID:
            filtered_lines.append(line)
            continue

        # ====================================================
        # MARK_CLASS_ID：
        # 点数超限或者被 NMS 删除的目标均不保留
        # ====================================================

        if line_index not in keep_line_indices:
            continue

        # ====================================================
        # 轮廓简化
        # ====================================================

        (
            simplified_points,
            original_count,
            simplified_count,
        ) = simplify_polygon_points(
            points,
            image_width,
            image_height,
        )

        original_points_count += original_count

        simplified_points_count += simplified_count

        # ====================================================
        # 重新生成 Label
        # ====================================================

        new_line = format_yolo_segmentation_line(
            class_id,
            simplified_points,
        )

        filtered_lines.append(new_line)

    return (
        filtered_lines,
        removed_count,
        point_removed_count,
        original_points_count,
        simplified_points_count,
    )


# ============================================================
# 判断 Label 是否为空
# ============================================================

def is_empty_label(label_path):
    """
    判断 TXT 是否为空。

    空文件或仅包含空白字符的文件均视为空标注。
    """

    try:

        content = label_path.read_text(
            encoding="utf-8"
        )

        return len(content.strip()) == 0

    except Exception:
        return None


# ============================================================
# 判断 Label 是否满足筛选条件
# ============================================================

def check_label(
        label_path,
        image_width,
        image_height,
):
    matched = False

    max_width = 0.0
    max_height = 0.0

    mark_count = 0

    try:

        with label_path.open(
                "r",
                encoding="utf-8",
        ) as f:

            for line in f:

                line = line.strip()

                if not line:
                    continue

                result = parse_yolo_segmentation_line(
                    line
                )

                if result is None:
                    continue

                class_id, points = result

                if class_id != MARK_CLASS_ID:
                    continue

                mark_count += 1

                (
                    _,
                    _,
                    _,
                    _,
                    width_px,
                    height_px,
                ) = calculate_polygon_bbox(
                    points,
                    image_width,
                    image_height,
                )

                max_width = max(
                    max_width,
                    width_px,
                )

                max_height = max(
                    max_height,
                    height_px,
                )

                if (
                        width_px > MIN_WIDTH
                        and
                        height_px > MIN_HEIGHT
                ):
                    matched = True

                    return (
                        True,
                        max_width,
                        max_height,
                        mark_count,
                    )

    except Exception:

        return (
            False,
            max_width,
            max_height,
            mark_count,
        )

    return (
        matched,
        max_width,
        max_height,
        mark_count,
    )


# ============================================================
# 复制文件
# ============================================================

def copy_file(
        source,
        destination,
):
    if destination.exists():

        if not OVERWRITE_EXISTING:
            return True

    try:

        shutil.copy2(
            source,
            destination,
        )

        return True

    except Exception:

        return False


# ============================================================
# 保存 Label
# ============================================================

def save_label(
        output_label_path,
        filtered_lines,
):
    try:

        if (
                output_label_path.exists()
                and not OVERWRITE_EXISTING
        ):
            return True

        with output_label_path.open(
                "w",
                encoding="utf-8",
        ) as f:

            f.writelines(
                filtered_lines
            )

        return True

    except Exception:

        return False


# ============================================================
# 主函数
# ============================================================

def main():
    if not LABELS_DIR.exists():
        raise FileNotFoundError(
            f"Labels 目录不存在：{LABELS_DIR}"
        )

    (
        output_images_dir,
        output_labels_dir,
    ) = create_output_dirs()

    image_mapping = build_image_mapping()

    label_paths = sorted(
        LABELS_DIR.glob("*.txt")
    )

    total_labels = len(label_paths)

    # ========================================================
    # 统计
    # ========================================================

    matched_count = 0

    empty_label_count = 0

    no_match_count = 0

    missing_image_count = 0

    failed_count = 0

    nms_removed_count = 0

    # 新增：边界点数量超限删除的目标数量
    point_removed_total = 0

    original_points_total = 0

    simplified_points_total = 0

    # ========================================================
    # 进度条
    # ========================================================

    progress = tqdm(
        label_paths,
        total=total_labels,
        desc="Processing",
        unit="label",
        dynamic_ncols=True,
    )

    # ========================================================
    # 逐个处理 Label
    # ========================================================

    for label_path in progress:

        image_path = image_mapping.get(
            label_path.stem
        )

        # ====================================================
        # 1. 查找对应图片
        # ====================================================

        if image_path is None:
            missing_image_count += 1
            continue

        # ====================================================
        # 2. 动态读取图片尺寸
        # ====================================================

        try:

            image_width, image_height = get_image_size(
                image_path
            )

        except Exception as e:

            failed_count += 1

            tqdm.write(
                f"图片读取失败：{image_path}，原因：{e}"
            )

            continue

        # ====================================================
        # 3. 判断是否为空标注
        # ====================================================

        empty_status = is_empty_label(
            label_path
        )

        if empty_status is None:
            failed_count += 1
            continue

        # ====================================================
        # 4. 空标注直接保留
        # ====================================================

        if empty_status:

            output_image_path = (
                    output_images_dir
                    / image_path.name
            )

            output_label_path = (
                    output_labels_dir
                    / label_path.name
            )

            image_success = copy_file(
                image_path,
                output_image_path,
            )

            if not image_success:
                failed_count += 1
                continue

            # 保存真正的空 TXT
            label_success = save_label(
                output_label_path,
                [],
            )

            if image_success and label_success:

                matched_count += 1
                empty_label_count += 1

            else:

                failed_count += 1

            continue

        # ====================================================
        # 5. 非空 Label：执行原有尺寸筛选
        # ====================================================

        (
            matched,
            _,
            _,
            mark_count,
        ) = check_label(
            label_path,
            image_width,
            image_height,
        )

        if mark_count == 0:
            no_match_count += 1
            continue

        if not matched:
            no_match_count += 1
            continue

        # ====================================================
        # 6. 执行 NMS + Polygon 简化
        # ====================================================

        result = nms_label(
            label_path,
            image_width,
            image_height,
        )

        if result is None:
            failed_count += 1
            continue

        (
            filtered_lines,
            removed_count,
            point_removed_count,
            original_points_count,
            simplified_points_count,
        ) = result

        nms_removed_count += removed_count

        point_removed_total += point_removed_count

        original_points_total += original_points_count

        simplified_points_total += simplified_points_count

        # ====================================================
        # 7. 输出路径
        # ====================================================

        output_image_path = (
                output_images_dir
                / image_path.name
        )

        output_label_path = (
                output_labels_dir
                / label_path.name
        )

        # ====================================================
        # 8. 复制图片
        # ====================================================

        image_success = copy_file(
            image_path,
            output_image_path,
        )

        if not image_success:
            failed_count += 1
            continue

        # ====================================================
        # 9. 保存 NMS + 简化后的 Label
        # ====================================================

        label_success = save_label(
            output_label_path,
            filtered_lines,
        )

        # ====================================================
        # 10. Image + Label 必须同时成功
        # ====================================================

        if image_success and label_success:

            matched_count += 1

        else:

            failed_count += 1

            # 防止 Image 无 Label
            if (
                    output_image_path.exists()
                    and not output_label_path.exists()
            ):

                try:
                    output_image_path.unlink()
                except Exception:
                    pass

            # 防止 Label 无 Image
            if (
                    output_label_path.exists()
                    and not output_image_path.exists()
            ):

                try:
                    output_label_path.unlink()
                except Exception:
                    pass

        progress.set_postfix(
            matched=matched_count,
            empty=empty_label_count,
            nms_removed=nms_removed_count,
            failed=failed_count,
        )

    progress.close()

    # ========================================================
    # 最终统计
    # ========================================================

    tqdm.write("")
    tqdm.write("=" * 55)
    tqdm.write("处理完成")
    tqdm.write("=" * 55)

    tqdm.write(
        f"Label 总数：{total_labels}"
    )

    tqdm.write(
        f"最终保留样本：{matched_count}"
    )

    tqdm.write(
        f"其中空标注样本：{empty_label_count}"
    )

    tqdm.write(
        f"不满足筛选条件：{no_match_count}"
    )

    tqdm.write(
        f"找不到对应图片：{missing_image_count}"
    )

    tqdm.write(
        f"处理失败：{failed_count}"
    )

    tqdm.write("-" * 55)

    tqdm.write(
        f"NMS 删除目标数量：{nms_removed_count}"
    )

    tqdm.write(
        f"边界点数量超限删除目标数量：{point_removed_total}"
    )

    tqdm.write(
        f"简化前轮廓点总数：{original_points_total}"
    )

    tqdm.write(
        f"简化后轮廓点总数：{simplified_points_total}"
    )

    if original_points_total > 0:
        reduction_ratio = (
                                  1
                                  - simplified_points_total
                                  / original_points_total
                          ) * 100

        tqdm.write(
            f"轮廓点减少比例：{reduction_ratio:.2f}%"
        )

    tqdm.write("-" * 55)

    tqdm.write(
        f"Images：{output_images_dir}"
    )

    tqdm.write(
        f"Labels：{output_labels_dir}"
    )

    tqdm.write("=" * 55)


# ============================================================
# 配置
# ============================================================

# ============================================================
# Polygon 轮廓简化参数
# ============================================================

# approxPolyDP 简化精度比例
# epsilon = Polygon 周长 * 此比例
#
# 越小：保留的轮廓点越多，越接近原始轮廓
# 越大：删除的轮廓点越多

POLYGON_SIMPLIFY_EPSILON_RATIO = 0.005

# 简化前后面积最大允许变化比例
# 超过该比例则放弃简化，保留原始轮廓

POLYGON_MAX_AREA_CHANGE_RATIO = 0.05

# 原始 Images

IMAGES_DIR = Path(
    "/data/database/glassobstacleDetection/baidu_glassobstacle_images_3/images"
)

# 原始 Labels

LABELS_DIR = Path(
    "/data/database/glassobstacleDetection/baidu_glassobstacle_images_3/Sam3_auto_labels"
)

# 输出 Dataset

OUTPUT_DIR = Path(
    "/data/database/glassobstacleDetection/baidu_glassobstacle_images_3/filtered_dataset"
)

# ============================================================
# Mark 类别
# ============================================================

# 0 = person
# 1 = carpet
# 2 = wire
# 3 = liquid
# 4 = plasticbag

MARK_CLASS_ID = 0

# ============================================================
# 筛选阈值
# ============================================================

# 单位：原始图片像素

MIN_WIDTH = 24
MIN_HEIGHT = 24

# ============================================================
# Mark 边界点压缩参数
# ============================================================

# 相邻保留边界点之间的最小像素距离
#
# 小于该距离的点会被压缩
#
# 例如：
# 2.0：轻度压缩
# 3.0：适度压缩
# 4.0：较明显压缩
# 5.0：较强压缩

MARK_POINT_MIN_DISTANCE_PX = 4.0

# 单条 MARK 标注允许的最大边界点数
# 注意：这里限制的是经过半径压缩之后的点数

MAX_MARK_POINTS = 200

"""
单条 Polygon 点数	评价	建议
3～10	非常简单	适合规则几何形状
10～20	比较简单	适合轮廓规则的物体
20～40	比较合理	适合大部分普通物体
40～60	较复杂	可以保留
60～100	比较密集	建议检查是否存在冗余点
100 以上	非常密集	建议重点检查和简化
"""

# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    main()

# !/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
递归扫描指定目录下的所有图像和 JSON 文件，
并统一移动到指定目标目录。

功能：
1. 递归遍历源目录
2. 筛选图像文件和 JSON 文件
3. 所有文件统一移动到目标目录
4. 文件重名时自动添加数字后缀，避免覆盖
5. 输出移动统计信息
"""

import os
import shutil
from pathlib import Path

# 支持的图像格式
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

# 是否移动 JSON 文件
MOVE_JSON = True


# ============================================================
# 2. 获取不重复的目标文件路径
# ============================================================

def get_unique_path(target_dir: Path, filename: str) -> Path:
    """
    如果目标文件已存在，则自动添加数字后缀。

    例如：
        image.jpg
        image_1.jpg
        image_2.jpg
    """

    target_path = target_dir / filename

    if not target_path.exists():
        return target_path

    stem = target_path.stem
    suffix = target_path.suffix

    index = 1

    while True:
        new_name = f"{stem}_{index}{suffix}"
        new_path = target_dir / new_name

        if not new_path.exists():
            return new_path

        index += 1


# ============================================================
# 3. 判断是否为需要移动的文件
# ============================================================

def is_target_file(file_path: Path) -> bool:
    extension = file_path.suffix.lower()

    # 图像文件
    if extension in IMAGE_EXTENSIONS:
        return True

    # JSON 文件
    if MOVE_JSON and extension == ".json":
        return True

    return False


# ============================================================
# 4. 递归扫描并移动文件
# ============================================================

def move_files(source_dir: Path, target_dir: Path):
    if not source_dir.exists():
        raise FileNotFoundError(f"源目录不存在: {source_dir}")

    if not source_dir.is_dir():
        raise NotADirectoryError(f"源路径不是目录: {source_dir}")

    # 创建目标目录
    target_dir.mkdir(parents=True, exist_ok=True)

    # 防止将目标目录放在源目录内部，否则可能扫描到移动后的文件
    source_resolved = source_dir.resolve()
    target_resolved = target_dir.resolve()

    if source_resolved == target_resolved or source_resolved in target_resolved.parents:
        raise ValueError("目标目录不能与源目录相同，也不能位于源目录内部！")

    # 统计信息
    total_scanned = 0
    total_moved = 0
    total_failed = 0

    print("=" * 70)
    print("递归文件移动程序")
    print("=" * 70)
    print(f"源目录: {source_dir}")
    print(f"目标目录: {target_dir}")
    print("=" * 70)

    # 先收集文件列表，避免边遍历边移动影响目录扫描
    files_to_move = []

    for root, dirs, files in os.walk(source_dir):

        # 不进入目标目录（适用于目标目录不在源目录内部的常规情况）
        for filename in files:

            file_path = Path(root) / filename

            if is_target_file(file_path):
                files_to_move.append(file_path)

    print(f"\n扫描完成，共发现 {len(files_to_move)} 个待移动文件。\n")

    # 开始移动
    for index, source_path in enumerate(files_to_move, 1):

        total_scanned += 1

        try:
            target_path = get_unique_path(
                target_dir,
                source_path.name
            )

            shutil.move(
                str(source_path),
                str(target_path)
            )

            total_moved += 1

            print(
                f"[{index}/{len(files_to_move)}] "
                f"移动成功: {source_path.name} "
                f"-> {target_path.name}"
            )

        except Exception as e:

            total_failed += 1

            print(
                f"[{index}/{len(files_to_move)}] "
                f"移动失败: {source_path}"
            )
            print(f"错误原因: {e}")

    # 输出统计
    print("\n" + "=" * 70)
    print("执行完成")
    print("=" * 70)
    print(f"扫描文件数量: {total_scanned}")
    print(f"成功移动数量: {total_moved}")
    print(f"移动失败数量: {total_failed}")
    print(f"目标目录: {target_dir}")
    print("=" * 70)


# ============================================================
# 1. 用户配置
# ============================================================

# 源目录：需要递归扫描的目录
SOURCE_DIR = Path("/data/robot_data/period_sampled/carpet_detection_date20261216/day")

# 目标目录：所有图像和 JSON 文件统一移动到这里
TARGET_DIR = Path("/data/robot_data/period_sampled/carpet_detection_date20261216/merged_sample_dataset")

# # 源目录：需要递归扫描的目录
# SOURCE_DIR = Path(
#     "/data/database/aws_origin_sample/images/wire_detection/date_20261204/total_hard_case/wire_segment/hardcases")
#
# # 目标目录：所有图像和 JSON 文件统一移动到这里
# TARGET_DIR = Path(
#     "/data/database/aws_origin_sample/images/wire_detection/date_20261204/total_hard_case/wire_segment/merged_sample_dataset")

# ============================================================
# 5. 主程序
# ============================================================

if __name__ == "__main__":

    try:
        move_files(
            SOURCE_DIR,
            TARGET_DIR
        )

    except Exception as e:
        print(f"\n程序执行失败: {e}")

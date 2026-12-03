# !/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
随机抽取指定比例的文件名称，并将对应的图像和 JSON 文件
移动到 wait_Awaiting_manual_reviewwen 文件夹。

功能：
1. 读取指定目录下所有图像和 JSON 文件。
2. 根据文件名（不含后缀）建立名称集合。
3. 随机抽取指定比例的名称。
4. 将抽中名称对应的图像和 JSON 文件移动到目标文件夹。
5. 未抽中的文件保持不变。
"""

import argparse
import random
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
    ".webp"
}


def move_random_files(input_dir, ratio=0.2, seed=None):
    input_dir = Path(input_dir)

    if not input_dir.exists():
        raise FileNotFoundError(f"目录不存在：{input_dir}")

    if not input_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{input_dir}")

    if not 0 <= ratio <= 1:
        raise ValueError("抽取比例必须在 0 到 1 之间")

    # target_dir = input_dir / TARGET_DIR_NAME
    target_dir = input_dir.parent / TARGET_DIR_NAME
    target_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. 读取当前目录下所有图像和 JSON 文件
    # --------------------------------------------------

    file_groups = {}

    for file_path in input_dir.iterdir():

        # 只处理文件，忽略文件夹
        if not file_path.is_file():
            continue

        # 忽略非图像、非 JSON 文件
        suffix = file_path.suffix.lower()

        if suffix not in IMAGE_EXTENSIONS and suffix != JSON_EXTENSION:
            continue

        # 文件名称，不包含后缀
        filename = file_path.stem

        file_groups.setdefault(filename, []).append(file_path)

    # 只保留同时存在图像和 JSON 的名称
    valid_names = []

    for name, paths in file_groups.items():

        has_image = any(
            p.suffix.lower() in IMAGE_EXTENSIONS
            for p in paths
        )

        has_json = any(
            p.suffix.lower() == JSON_EXTENSION
            for p in paths
        )

        if has_image and has_json:
            valid_names.append(name)

    valid_names.sort()

    total_count = len(valid_names)

    print("=" * 60)
    print(f"有效图像-JSON 文件组数量：{total_count}")
    print(f"随机抽取比例：{ratio:.2%}")

    if total_count == 0:
        print("没有找到同时具有图像和 JSON 文件的文件组。")
        return

    # --------------------------------------------------
    # 2. 随机抽取指定比例的名称
    # --------------------------------------------------

    if seed is not None:
        random.seed(seed)

    sample_count = int(total_count * ratio)

    selected_names = random.sample(
        valid_names,
        sample_count
    )

    print(f"计划移动文件组数量：{sample_count}")

    # --------------------------------------------------
    # 3. 移动对应的图像和 JSON 文件
    # --------------------------------------------------

    moved_count = 0
    skipped_count = 0

    for name in selected_names:

        paths = file_groups[name]

        # 先检查是否存在目标文件重名，避免部分移动
        conflicts = [
            p.name
            for p in paths
            if (target_dir / p.name).exists()
        ]

        if conflicts:
            print(f"[SKIP] {name}：目标文件已存在：{conflicts}")
            skipped_count += 1
            continue

        # 移动该名称对应的所有图像和 JSON 文件
        for file_path in paths:
            destination = target_dir / file_path.name

            shutil.move(
                str(file_path),
                str(destination)
            )

            print(f"[MOVE] {file_path.name}")

        moved_count += 1

    # --------------------------------------------------
    # 4. 输出统计信息
    # --------------------------------------------------

    print("=" * 60)
    print("处理完成")
    print(f"原始有效文件组数量：{total_count}")
    print(f"计划抽取数量：{sample_count}")
    print(f"实际移动数量：{moved_count}")
    print(f"跳过数量：{skipped_count}")
    print(f"剩余文件组数量：{total_count - moved_count}")
    print(f"目标目录：{target_dir}")
    print("=" * 60)


# JSON 标注后缀
JSON_EXTENSION = ".json"

# 目标文件夹名称
TARGET_DIR_NAME = "wait_Awaiting_manual_reviewwen"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="随机抽取图像和 JSON 文件组并移动"
    )

    parser.add_argument(
        "input_dir",
        nargs="?",
        default="/data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered",
        help="图像和 JSON 文件所在目录"
    )

    parser.add_argument(
        "--ratio",
        type=float,
        default=0.3,
        help="随机抽取比例，默认 0.2，即 20%%"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，设置后可以复现抽样结果"
    )

    args = parser.parse_args()

    move_random_files(
        input_dir=args.input_dir,
        ratio=args.ratio,
        seed=args.seed
    )

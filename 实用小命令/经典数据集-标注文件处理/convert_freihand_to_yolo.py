"""
将 FreiHAND 数据集转换为 YOLOv8 检测数据集格式。
"""

import random
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

# ============================================================
# 1. 配置区域
# ============================================================

# FreiHAND 原始数据目录
SOURCE_DIR = Path(
    "/home/chenkejing/database/HandDetect/archive"
)

# YOLO 数据集输出目录
OUTPUT_DIR = Path(
    "/home/chenkejing/database/HandDetect/FreiHAND_yolo_det"
)

# 训练集比例
TRAIN_RATIO = 0.98

# 随机种子
RANDOM_SEED = 42

# 类别
CLASS_ID = 0
CLASS_NAME = "hand"

# FreiHAND 原始独立样本数量
BASE_SAMPLE_COUNT = 32560

# 每个原始样本对应的 RGB 版本
# gs: 原始绿幕版本
# hom: homogenized
# sample: sample-point colorization
# auto: automatic colorization
VERSIONS = {
    "gs": 0,
    "hom": 1,
    "sample": 2,
    "auto": 3,
}

# 是否使用全部四种 RGB 版本
USE_ALL_VERSIONS = True

# Mask 二值化阈值
# 如果预览发现手部轮廓不完整，可以调整
MASK_THRESHOLD = 127

# 最小手部面积，过滤异常 Mask
MIN_MASK_AREA = 10

# 是否覆盖已有输出目录
# True：重新生成
# False：如果输出目录存在则停止
OVERWRITE = False

# ============================================================
# 2. 初始化目录
# ============================================================

TRAIN_IMAGE_DIR = OUTPUT_DIR / "images" / "train"
VAL_IMAGE_DIR = OUTPUT_DIR / "images" / "val"

TRAIN_LABEL_DIR = OUTPUT_DIR / "labels" / "train"
VAL_LABEL_DIR = OUTPUT_DIR / "labels" / "val"

PREVIEW_DIR = OUTPUT_DIR / "preview"


def initialize_directories():
    if OUTPUT_DIR.exists():

        if not OVERWRITE:
            raise FileExistsError(
                f"输出目录已经存在：{OUTPUT_DIR}\n"
                "如需重新生成，请设置 OVERWRITE=True"
            )

        shutil.rmtree(OUTPUT_DIR)

    for directory in [
        TRAIN_IMAGE_DIR,
        VAL_IMAGE_DIR,
        TRAIN_LABEL_DIR,
        VAL_LABEL_DIR,
        PREVIEW_DIR,
    ]:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )


# ============================================================
# 3. 读取 Mask 并计算 YOLO 检测框
# ============================================================

def get_yolo_bbox(mask_path):
    mask = cv2.imread(
        str(mask_path),
        cv2.IMREAD_UNCHANGED
    )

    if mask is None:
        return None

    # 兼容灰度 Mask 和 RGB Mask
    if mask.ndim == 3:

        # 只要任一颜色通道超过阈值，就认为属于手部
        binary = np.max(mask, axis=2) > MASK_THRESHOLD

    else:

        binary = mask > MASK_THRESHOLD

    ys, xs = np.where(binary)

    if len(xs) < MIN_MASK_AREA:
        return None

    height, width = binary.shape

    x_min = int(xs.min())
    x_max = int(xs.max()) + 1

    y_min = int(ys.min())
    y_max = int(ys.max()) + 1

    # 限制边界
    x_min = max(0, x_min)
    y_min = max(0, y_min)

    x_max = min(width, x_max)
    y_max = min(height, y_max)

    box_width = x_max - x_min
    box_height = y_max - y_min

    if box_width <= 0 or box_height <= 0:
        return None

    # YOLO 归一化坐标
    x_center = (x_min + x_max) / 2.0 / width
    y_center = (y_min + y_max) / 2.0 / height

    w = box_width / width
    h = box_height / height

    return (
        x_center,
        y_center,
        w,
        h,
        (x_min, y_min, x_max, y_max)
    )


# ============================================================
# 4. 生成可视化预览
# ============================================================

def save_preview(image_path, bbox, output_path):
    image = cv2.imread(str(image_path))

    if image is None:
        return

    x_min, y_min, x_max, y_max = bbox

    cv2.rectangle(
        image,
        (x_min, y_min),
        (x_max - 1, y_max - 1),
        (0, 255, 0),
        2
    )

    cv2.putText(
        image,
        "hand",
        (x_min, max(20, y_min - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1
    )

    cv2.imwrite(
        str(output_path),
        image
    )


# ============================================================
# 5. 主转换逻辑
# ============================================================

def main():
    rgb_dir = SOURCE_DIR / "training" / "rgb"
    mask_dir = SOURCE_DIR / "training" / "mask"

    if not rgb_dir.exists():
        raise FileNotFoundError(rgb_dir)

    if not mask_dir.exists():
        raise FileNotFoundError(mask_dir)

    versions = (
        VERSIONS
        if USE_ALL_VERSIONS
        else {"gs": 0}
    )

    print("=" * 65)
    print("FreiHAND -> YOLOv8 Detection Dataset")
    print("=" * 65)

    print("原始数据：", SOURCE_DIR)
    print("输出目录：", OUTPUT_DIR)
    print("RGB 版本：", list(versions.keys()))

    initialize_directories()

    # --------------------------------------------------------
    # 先按照原始样本 ID 划分训练集和验证集
    # --------------------------------------------------------

    sample_ids = list(range(BASE_SAMPLE_COUNT))

    random.seed(RANDOM_SEED)
    random.shuffle(sample_ids)

    train_count = int(
        BASE_SAMPLE_COUNT * TRAIN_RATIO
    )

    train_ids = set(sample_ids[:train_count])
    val_ids = set(sample_ids[train_count:])

    print("\n原始独立样本数量：", BASE_SAMPLE_COUNT)
    print("训练集原始样本：", len(train_ids))
    print("验证集原始样本：", len(val_ids))

    # --------------------------------------------------------
    # 开始转换
    # --------------------------------------------------------

    success_count = 0
    missing_count = 0
    empty_mask_count = 0

    preview_count = 0
    PREVIEW_MAX = 30

    total = BASE_SAMPLE_COUNT * len(versions)

    for sample_id in tqdm(
            range(BASE_SAMPLE_COUNT),
            desc="Converting FreiHAND"
    ):

        # Mask 只有一份，对应原始样本 ID
        mask_path = mask_dir / f"{sample_id:08d}.jpg"

        if not mask_path.exists():
            missing_count += 1
            continue

        bbox_result = get_yolo_bbox(mask_path)

        if bbox_result is None:
            empty_mask_count += 1
            continue

        x_center, y_center, box_w, box_h, bbox = bbox_result

        if sample_id in train_ids:

            image_output_dir = TRAIN_IMAGE_DIR
            label_output_dir = TRAIN_LABEL_DIR

        else:

            image_output_dir = VAL_IMAGE_DIR
            label_output_dir = VAL_LABEL_DIR

        # ----------------------------------------------------
        # 同一个样本的不同 RGB 版本使用相同 Mask
        # ----------------------------------------------------

        for version_name, version_index in versions.items():

            image_id = (
                    sample_id
                    + version_index * BASE_SAMPLE_COUNT
            )

            image_name = f"{image_id:08d}.jpg"

            image_path = rgb_dir / image_name

            if not image_path.exists():
                missing_count += 1
                continue

            # 读取图片，确认图片尺寸和 Mask 一致
            image = cv2.imread(str(image_path))

            if image is None:
                missing_count += 1
                continue

            image_height, image_width = image.shape[:2]

            mask = cv2.imread(
                str(mask_path),
                cv2.IMREAD_UNCHANGED
            )

            if mask is None:
                missing_count += 1
                continue

            mask_height, mask_width = mask.shape[:2]

            if (
                    image_width != mask_width
                    or image_height != mask_height
            ):
                print(
                    f"\n[尺寸不一致] {image_name}: "
                    f"image={image_width}x{image_height}, "
                    f"mask={mask_width}x{mask_height}"
                )

                missing_count += 1
                continue

            # 输出文件名添加版本信息，便于追溯
            output_stem = (
                f"{sample_id:08d}_{version_name}"
            )

            output_image = (
                    image_output_dir /
                    f"{output_stem}.jpg"
            )

            output_label = (
                    label_output_dir /
                    f"{output_stem}.txt"
            )

            # 复制原始图片，不修改图像内容
            shutil.copy2(
                image_path,
                output_image
            )

            # 写入 YOLO 检测标签
            with open(
                    output_label,
                    "w",
                    encoding="utf-8"
            ) as f:

                f.write(
                    f"{CLASS_ID} "
                    f"{x_center:.8f} "
                    f"{y_center:.8f} "
                    f"{box_w:.8f} "
                    f"{box_h:.8f}\n"
                )

            # 保存前30张可视化预览
            if preview_count < PREVIEW_MAX:
                preview_path = (
                        PREVIEW_DIR /
                        f"{output_stem}.jpg"
                )

                save_preview(
                    image_path,
                    bbox,
                    preview_path
                )

                preview_count += 1

            success_count += 1

    # ========================================================
    # 6. 生成 YOLO 数据集 YAML
    # ========================================================

    yaml_path = OUTPUT_DIR / "freihand.yaml"

    yaml_content = f"""path: {OUTPUT_DIR.resolve()}
train: images/train
val: images/val

nc: 1

names:
  0: hand
"""

    with open(
            yaml_path,
            "w",
            encoding="utf-8"
    ) as f:

        f.write(yaml_content)

    # ========================================================
    # 7. 输出统计
    # ========================================================

    print("\n" + "=" * 65)
    print("转换完成")
    print("=" * 65)

    print("理论图片数量：", total)
    print("成功转换图片：", success_count)
    print("缺失或异常图片：", missing_count)
    print("缺失或空 Mask：", empty_mask_count)

    print(
        "训练图片数量：",
        len(list(TRAIN_IMAGE_DIR.glob("*.jpg")))
    )

    print(
        "验证图片数量：",
        len(list(VAL_IMAGE_DIR.glob("*.jpg")))
    )

    print("YOLO YAML：", yaml_path)
    print("预览目录：", PREVIEW_DIR)

    print("\n类别定义：")
    print(f"{CLASS_ID}: {CLASS_NAME}")

    print("\n建议先检查 preview 目录中的标注框。")


if __name__ == "__main__":
    main()

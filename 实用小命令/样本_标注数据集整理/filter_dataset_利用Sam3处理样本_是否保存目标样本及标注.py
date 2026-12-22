import argparse
import os

from tqdm import tqdm


def read_txt_classes(txt_path):
    """
    读取 YOLOv8-seg TXT 标注文件中的所有类别 ID。

    YOLOv8-seg 格式：
    class_id x1 y1 x2 y2 x3 y3 ...

    只读取每一行的第一个字段，即类别 ID。
    """

    classes = set()

    if not os.path.isfile(txt_path):
        return classes

    with open(txt_path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            try:
                class_id = int(float(parts[0]))
                classes.add(class_id)

            except (ValueError, IndexError):
                print(
                    f"[Warning] Invalid annotation: "
                    f"{txt_path}, line {line_num}"
                )

    return classes


def process_dataset(
        imgs_dir,
        labels_dir,
        target_class=0,
        delete_mode=False,
        execute=False
):
    """
    根据目标类别筛选或删除图像及标注文件。

    Args:
        imgs_dir:
            图像文件夹。

        labels_dir:
            YOLOv8-seg TXT 标注文件夹。

        target_class:
            目标类别 ID，默认 0。

        delete_mode:
            False: 只保留含目标类别的图像及标注。
            True: 删除含目标类别的图像及标注。

        execute:
            False: 仅预览，不实际删除。
            True: 执行实际删除。
    """

    image_exts = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp"
    )

    if not os.path.isdir(imgs_dir):
        raise FileNotFoundError(
            f"Image directory does not exist: {imgs_dir}"
        )

    if not os.path.isdir(labels_dir):
        raise FileNotFoundError(
            f"Label directory does not exist: {labels_dir}"
        )

    # 防止图片和标签目录相同，避免误删
    if os.path.samefile(imgs_dir, labels_dir):
        raise ValueError("Image directory and label directory cannot be the same.")

    # 获取图片文件
    img_list = sorted([
        f for f in os.listdir(imgs_dir)
        if f.lower().endswith(image_exts)
           and os.path.isfile(os.path.join(imgs_dir, f))
    ])

    print("\n" + "=" * 65)
    print("YOLOv8-seg Dataset Category Filter")
    print("=" * 65)

    print(f"Images directory: {imgs_dir}")
    print(f"Labels directory: {labels_dir}")
    print(f"Target class: {target_class}")
    print(f"Delete mode: {delete_mode}")
    print(f"Execute deletion: {execute}")
    print(f"Total images: {len(img_list)}")

    # 统计信息
    matched_images = 0
    unmatched_images = 0
    missing_labels = 0
    empty_labels = 0
    invalid_labels = 0
    deleted_images = 0
    deleted_labels = 0

    # 待删除文件
    files_to_delete = []

    for img_name in tqdm(img_list, desc="Scanning dataset"):

        img_path = os.path.join(imgs_dir, img_name)

        # 根据图片文件名获取对应 TXT
        txt_name = os.path.splitext(img_name)[0] + ".txt"
        txt_path = os.path.join(labels_dir, txt_name)

        # 没有对应标签文件，默认保留图片
        if not os.path.isfile(txt_path):
            missing_labels += 1
            continue

        # 读取类别信息
        classes = read_txt_classes(txt_path)

        # 空标签文件
        if not classes:
            empty_labels += 1

        # 判断是否包含目标类别
        has_target_class = target_class in classes

        if has_target_class:
            matched_images += 1
        else:
            unmatched_images += 1

        # delete_mode=False：
        # 只保留含目标类别的图片
        #
        # delete_mode=True：
        # 删除含目标类别的图片
        should_delete = (
            has_target_class if delete_mode
            else not has_target_class
        )

        if should_delete:
            files_to_delete.append((img_path, txt_path))

    # 输出扫描结果
    print("\n" + "=" * 65)
    print("Scan completed!")
    print("=" * 65)

    print(f"Total images:              {len(img_list)}")
    print(f"Images with target class:  {matched_images}")
    print(f"Images without target:     {unmatched_images}")
    print(f"Images missing labels:     {missing_labels}")
    print(f"Empty label files:         {empty_labels}")
    print(f"Files to delete:           {len(files_to_delete)}")

    if delete_mode:
        print("\nOperation: DELETE images containing target class")
    else:
        print("\nOperation: KEEP images containing target class")

    # 预览模式
    if not execute:
        print("\n[Preview Mode] No files have been deleted.")
        print("Use --execute to perform actual deletion.")

        print("\nFirst 20 files that would be deleted:")

        for img_path, txt_path in files_to_delete[:20]:
            print(f"Image: {img_path}")
            print(f"Label: {txt_path}")

        print("=" * 65)
        return

    # 实际删除
    print("\nStarting deletion...")

    for img_path, txt_path in tqdm(
            files_to_delete,
            desc="Deleting files"
    ):

        try:
            if os.path.isfile(img_path):
                os.remove(img_path)
                deleted_images += 1

            if os.path.isfile(txt_path):
                os.remove(txt_path)
                deleted_labels += 1

        except OSError as e:
            print(f"\n[Error] Failed to delete {img_path}: {e}")

    # 最终统计
    print("\n" + "=" * 65)
    print("Processing completed!")
    print("=" * 65)

    print(f"Deleted images: {deleted_images}")
    print(f"Deleted labels: {deleted_labels}")
    print(f"Target class: {target_class}")
    print(f"Delete mode: {delete_mode}")
    print("=" * 65)


def parse_args():
    parser = argparse.ArgumentParser(
        description="YOLOv8-seg Dataset Category Filter"
    )

    parser.add_argument(
        "--imgs_dir",
        type=str,
        required=True,
        help="Directory containing images"
    )

    parser.add_argument(
        "--labels_dir",
        type=str,
        required=True,
        help="Directory containing YOLOv8-seg TXT labels"
    )

    parser.add_argument(
        "--target_class",
        type=int,
        default=0,
        help="Target class ID (default: 0)"
    )

    parser.add_argument(
        "--delete_mode",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "True: delete images containing target class. "
            "False: keep images containing target class."
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete files. Without this flag, only preview."
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    process_dataset(
        imgs_dir=args.imgs_dir,
        labels_dir=args.labels_dir,
        target_class=args.target_class,
        delete_mode=args.delete_mode,
        execute=args.execute
    )

"""
先预览，执行删除：
python 实用小命令/样本_标注数据集整理/filter_dataset_利用Sam3处理样本_是否保存目标样本及标注.py \
    --imgs_dir /home/chenkejing/PycharmProjects/ultralytics/results/hand_exist_sample/images \
    --labels_dir /home/chenkejing/PycharmProjects/ultralytics/results/hand_exist_sample/Sam3_auto_labels \
    --delete_mode


确认统计结果正确后，执行：
python filter_dataset.py \
    --imgs_dir /data/dataset/images \
    --labels_dir /data/dataset/labels \
    --execute


2. 删除类别0，只保留其他类别
python 实用小命令/样本_标注数据集整理/filter_dataset_利用Sam3处理样本_是否保存目标样本及标注.py \
    --imgs_dir /home/chenkejing/PycharmProjects/ultralytics/results/hand_exist_sample/images \
    --labels_dir /home/chenkejing/PycharmProjects/ultralytics/results/hand_exist_sample/Sam3_auto_labels \
    --target_class 0 \
    --delete_mode \
    --execute
    
    
"""

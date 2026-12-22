import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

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


def collect_files(src_dir, extensions=None):
    """
    递归收集指定目录下的文件。

    extensions:
        None：收集所有文件
        set：只收集指定后缀的文件
    """
    src_dir = Path(src_dir)

    files = []

    for root, dirs, filenames in os.walk(src_dir):
        for filename in filenames:
            file_path = Path(root) / filename

            if extensions is not None:
                if file_path.suffix.lower() not in extensions:
                    continue

            files.append(file_path)

    return files


def move_single_file(args):
    """
    移动单个文件。
    """
    src_file, dst_file, overwrite = args

    try:
        src_file = Path(src_file)
        dst_file = Path(dst_file)

        # 创建目标目录
        dst_file.parent.mkdir(parents=True, exist_ok=True)

        # 目标文件存在时的处理
        if dst_file.exists():

            if overwrite:
                dst_file.unlink()

            else:
                return False, "skip"

        # 移动文件
        shutil.move(str(src_file), str(dst_file))

        return True, "move"

    except Exception as e:
        return False, str(e)


def move_directory_files(
        src_dir,
        dst_dir,
        extensions=None,
        workers=32,
        overwrite=False,
        desc="Moving files"
):
    """
    移动指定目录下的文件。

    保留源目录中的相对路径结构。
    """

    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)

    if not src_dir.exists():
        raise FileNotFoundError(
            f"Source directory does not exist: {src_dir}"
        )

    if not src_dir.is_dir():
        raise NotADirectoryError(
            f"Source path is not a directory: {src_dir}"
        )

    dst_dir.mkdir(parents=True, exist_ok=True)

    # 收集文件
    files = collect_files(src_dir, extensions)

    print(f"\n{desc}")
    print(f"Source      : {src_dir}")
    print(f"Destination : {dst_dir}")
    print(f"Total files : {len(files)}")

    tasks = []

    for src_file in files:
        # 保留相对路径
        relative_path = src_file.relative_to(src_dir)

        dst_file = dst_dir / relative_path

        tasks.append(
            (src_file, dst_file, overwrite)
        )

    moved = 0
    skipped = 0
    failed = 0
    errors = []

    with ThreadPoolExecutor(max_workers=workers) as executor:

        futures = [
            executor.submit(move_single_file, task)
            for task in tasks
        ]

        for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=desc
        ):

            success, status = future.result()

            if success:
                moved += 1

            elif status == "skip":
                skipped += 1

            else:
                failed += 1
                errors.append(status)

    print(f"\n{desc} finished:")
    print(f"Moved   : {moved}")
    print(f"Skipped : {skipped}")
    print(f"Failed  : {failed}")

    if errors:
        print("\nFirst 10 errors:")
        for error in errors[:10]:
            print(error)

    return {
        "total": len(files),
        "moved": moved,
        "skipped": skipped,
        "failed": failed,
    }


def move_yolo_dataset(
        src_images_dir,
        src_labels_dir,
        dst_images_dir,
        dst_labels_dir,
        workers=32,
        overwrite=False,
):
    """
    移动 YOLO 数据集。

    images:
        只移动支持的图像文件。

    labels:
        只移动 txt 标注文件。

    两个目录分别保留原有相对路径结构。
    """

    print("\n========== YOLO Dataset Move ==========")

    print("\nSource:")
    print(f"Images: {src_images_dir}")
    print(f"Labels: {src_labels_dir}")

    print("\nDestination:")
    print(f"Images: {dst_images_dir}")
    print(f"Labels: {dst_labels_dir}")

    # 1. 移动图像
    image_result = move_directory_files(
        src_dir=src_images_dir,
        dst_dir=dst_images_dir,
        extensions=IMAGE_EXTENSIONS,
        workers=workers,
        overwrite=overwrite,
        desc="Moving images"
    )

    # 2. 移动标签
    label_result = move_directory_files(
        src_dir=src_labels_dir,
        dst_dir=dst_labels_dir,
        extensions={".txt"},
        workers=workers,
        overwrite=overwrite,
        desc="Moving labels"
    )

    # 汇总结果
    print("\n========== YOLO Dataset Move Done ==========")

    print("\nImages:")
    print(f"Total   : {image_result['total']}")
    print(f"Moved   : {image_result['moved']}")
    print(f"Skipped : {image_result['skipped']}")
    print(f"Failed  : {image_result['failed']}")

    print("\nLabels:")
    print(f"Total   : {label_result['total']}")
    print(f"Moved   : {label_result['moved']}")
    print(f"Skipped : {label_result['skipped']}")
    print(f"Failed  : {label_result['failed']}")

    print("\n============================================")

    return image_result, label_result


if __name__ == "__main__":
    # # ==============================
    # # 源数据集目录
    # # ==============================
    #
    # src_images_dir = (
    #     "/data/database/aws_origin_sample/images/wire_detection_sam3_hardcases/date_20261201/segsegment_database_augmentor_20261204_batch2/images"
    # )
    #
    # src_labels_dir = (
    #     "/data/database/aws_origin_sample/images/wire_detection_sam3_hardcases/date_20261201/segsegment_database_augmentor_20261204_batch2/labels"
    # )
    #
    # # ==============================
    # # 目标数据集目录
    # # ==============================
    #
    # dst_images_dir = (
    #     "/data/database/AITotal_SegmentDatabase/wireDatabaseSegment/date_20261204/images/train"
    # )
    #
    # dst_labels_dir = (
    #     "/data/database/AITotal_SegmentDatabase/wireDatabaseSegment/date_20261204/labels/train"
    # )

    # ==============================
    # 源数据集目录
    # ==============================

    src_images_dir = (
        "/home/chenkejing/database/HandDetect/hand.v2i.yolov8_random_sample/images/train"
    )

    src_labels_dir = (
        "/home/chenkejing/database/HandDetect/hand.v2i.yolov8_random_sample/labels/train"
    )

    # ==============================
    # 目标数据集目录
    # ==============================

    dst_images_dir = (
        "/data/database/AITotal_ProjectDatabase/handDatabaseProgrem/date_20261222/images/train"
    )

    dst_labels_dir = (
        "/data/database/AITotal_ProjectDatabase/handDatabaseProgrem/date_20261222/labels/train"
    )

    # ==============================
    # 移动参数
    # ==============================

    WORKERS = 32

    # False：目标文件存在时跳过，不覆盖
    # True：目标文件存在时覆盖
    OVERWRITE = False

    move_yolo_dataset(
        src_images_dir=src_images_dir,
        src_labels_dir=src_labels_dir,
        dst_images_dir=dst_images_dir,
        dst_labels_dir=dst_labels_dir,
        workers=WORKERS,
        overwrite=OVERWRITE,
    )

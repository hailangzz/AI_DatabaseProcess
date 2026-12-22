import os
import random
import shlex
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 随机种子
# 固定随机种子，保证每次执行抽取到的样本一致
RANDOM_SEED = 42

# 训练图片目录（相对于 SOURCE_ROOT）
TRAIN_IMAGE_DIR = "images/train"

# 训练标签目录（相对于 SOURCE_ROOT）
TRAIN_LABEL_DIR = "labels/train"

# 图片允许的后缀
IMAGE_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

# 标签后缀
LABEL_SUFFIX = ".txt"

# 缺失标签是否允许
# True：允许图片没有对应 TXT（例如纯背景负样本）
# False：发现缺失标签时终止程序
ALLOW_MISSING_TRAIN_LABELS = True

# -------------------- 传输配置 --------------------

# 并发线程数
MAX_WORKERS = 32

# 是否启用 rsync 压缩
# 图片一般已经压缩，建议 False
RSYNC_COMPRESS = False

# 是否覆盖目标端已存在的文件
# False：目标文件存在就跳过
# True：允许根据文件大小和修改时间同步更新
OVERWRITE = False

# 连接超时时间
CONNECT_TIMEOUT = 15

# 失败后重试次数
RETRY_TIMES = 2

# 每次失败重试间隔（秒）
RETRY_INTERVAL = 2

# -------------------- 清单配置 --------------------

# 抽样清单输出目录（保存在服务器 A）
MANIFEST_DIR = "./transfer_manifest"

# ============================================================
# 2. Statistics
# ============================================================

lock = threading.Lock()

total_files = 0
total_bytes = 0

processed_files = 0
success_files = 0
skipped_files = 0
failed_files = 0

transferred_bytes = 0


# ============================================================
# 3. Utility
# ============================================================

def sizeof_fmt(num):
    for unit in ["B", "KB", "MB", "GB", "TB"]:

        if num < 1024:
            return f"{num:.2f} {unit}"

        num /= 1024

    return f"{num:.2f} PB"


def print_progress():
    percent = (
        processed_files / total_files * 100
        if total_files else 0
    )

    print(
        f"\r进度: {processed_files}/{total_files} "
        f"| 已传输: {success_files} "
        f"| 已跳过: {skipped_files} "
        f"| 失败: {failed_files} "
        f"| 实际传输: {sizeof_fmt(transferred_bytes)} "
        f"| {percent:.2f}%",
        end="",
        flush=True,
    )


def is_relative_to_dir(relative_path, directory):
    """
    判断文件是否位于指定目录及其子目录中。
    """

    relative_path = Path(relative_path)
    directory = Path(directory)

    try:
        relative_path.relative_to(directory)
        return True

    except ValueError:
        return False


def get_all_local_files(root):
    """
    递归扫描目录下的所有普通文件。

    返回：
        relative_path -> (absolute_path, file_size)
    """

    result = {}

    for current_root, _, filenames in os.walk(root):

        for filename in filenames:

            full_path = os.path.join(
                current_root,
                filename,
            )

            if not os.path.isfile(full_path):
                continue

            relative_path = os.path.relpath(
                full_path,
                root,
            )

            relative_path = Path(relative_path)

            file_size = os.path.getsize(full_path)

            result[relative_path] = (
                full_path,
                file_size,
            )

    return result


# ============================================================
# 4. YOLO Train Random Sampling
# ============================================================

def sample_train_dataset(all_files):
    """
    对 YOLO 训练集 images/train 进行随机抽样。

    labels/train 根据图片文件名严格匹配。

    其他目录全部保留。

    返回：
        selected_files:
            待传输文件列表

        sample_info:
            抽样统计信息
    """

    print("\n" + "=" * 65)
    print("YOLOv8-seg 训练集随机抽样")
    print("=" * 65)

    train_image_dir = Path(TRAIN_IMAGE_DIR)
    train_label_dir = Path(TRAIN_LABEL_DIR)

    # --------------------------------------------------------
    # 1. 找出训练图片
    # --------------------------------------------------------

    train_images = []

    for relative_path, file_info in all_files.items():

        if not is_relative_to_dir(
                relative_path,
                train_image_dir,
        ):
            continue

        suffix = relative_path.suffix.lower()

        if suffix not in IMAGE_SUFFIXES:
            continue

        train_images.append(
            relative_path
        )

    train_images.sort()

    total_train_images = len(train_images)

    print(f"训练集图片总数: {total_train_images}")

    # --------------------------------------------------------
    # 2. 随机抽样
    # --------------------------------------------------------

    if ENABLE_TRAIN_SAMPLING:

        if not 0 <= TRAIN_SAMPLE_RATIO <= 1:
            raise ValueError(
                "TRAIN_SAMPLE_RATIO 必须在 0 到 1 之间"
            )

        sample_count = int(
            total_train_images * TRAIN_SAMPLE_RATIO + 0.5
        )

        # 比例大于 0 且存在图片时，至少抽取一张
        if TRAIN_SAMPLE_RATIO > 0 and total_train_images > 0:
            sample_count = max(1, sample_count)

        sample_count = min(
            sample_count,
            total_train_images,
        )

        rng = random.Random(RANDOM_SEED)

        selected_images = rng.sample(
            train_images,
            sample_count,
        )

        selected_images.sort()

    else:

        selected_images = train_images

    print(
        f"抽样比例: "
        f"{TRAIN_SAMPLE_RATIO * 100:.2f}%"
        if ENABLE_TRAIN_SAMPLING
        else "抽样比例: 100%（未启用抽样）"
    )

    print(f"实际抽取图片: {len(selected_images)}")

    # --------------------------------------------------------
    # 3. 图片和标签配对
    # --------------------------------------------------------

    selected_files = {}

    missing_labels = []

    selected_label_count = 0

    for image_relative_path in selected_images:

        # 加入图片
        selected_files[image_relative_path] = (
            all_files[image_relative_path]
        )

        # 根据图片相对路径构建标签路径
        #
        # images/train/001.jpg
        # 对应
        # labels/train/001.txt

        image_subpath = image_relative_path.relative_to(
            train_image_dir
        )

        label_relative_path = (
                train_label_dir
                / image_subpath.with_suffix(LABEL_SUFFIX)
        )

        if label_relative_path in all_files:

            selected_files[label_relative_path] = (
                all_files[label_relative_path]
            )

            selected_label_count += 1

        else:

            missing_labels.append(
                str(image_relative_path)
            )

    # --------------------------------------------------------
    # 4. 检查标签完整性
    # --------------------------------------------------------

    print(f"匹配到的 TXT 标签: {selected_label_count}")

    print(f"缺失标签图片数量: {len(missing_labels)}")

    if missing_labels:

        missing_label_file = os.path.join(
            MANIFEST_DIR,
            "missing_train_labels.txt",
        )

        os.makedirs(
            MANIFEST_DIR,
            exist_ok=True,
        )

        with open(
                missing_label_file,
                "w",
                encoding="utf-8",
        ) as f:

            for image_path in missing_labels:
                f.write(image_path + "\n")

        print(
            f"缺失标签清单: {missing_label_file}"
        )

        if not ALLOW_MISSING_TRAIN_LABELS:
            raise RuntimeError(
                "训练图片存在缺失标签，请检查数据集"
            )

    # --------------------------------------------------------
    # 5. 保留其他全部文件
    # --------------------------------------------------------

    for relative_path, file_info in all_files.items():

        # images/train 不再全量传输
        if is_relative_to_dir(
                relative_path,
                train_image_dir,
        ):
            continue

        # labels/train 不再全量传输
        if is_relative_to_dir(
                relative_path,
                train_label_dir,
        ):
            continue

        # 其他文件全部保留
        selected_files[relative_path] = file_info

    # --------------------------------------------------------
    # 6. 保存抽样清单
    # --------------------------------------------------------

    os.makedirs(
        MANIFEST_DIR,
        exist_ok=True,
    )

    image_manifest = os.path.join(
        MANIFEST_DIR,
        "train_sample_images.txt",
    )

    label_manifest = os.path.join(
        MANIFEST_DIR,
        "train_sample_labels.txt",
    )

    with open(
            image_manifest,
            "w",
            encoding="utf-8",
    ) as f:

        for image_path in selected_images:
            f.write(str(image_path) + "\n")

    selected_labels = [
        str(path)
        for path in selected_files
        if is_relative_to_dir(path, train_label_dir)
    ]

    selected_labels.sort()

    with open(
            label_manifest,
            "w",
            encoding="utf-8",
    ) as f:

        for label_path in selected_labels:
            f.write(label_path + "\n")

    # --------------------------------------------------------
    # 7. 抽样统计
    # --------------------------------------------------------

    sample_info = {
        "total_train_images": total_train_images,
        "selected_train_images": len(selected_images),
        "selected_train_labels": selected_label_count,
        "missing_labels": len(missing_labels),
        "sample_ratio": TRAIN_SAMPLE_RATIO,
        "random_seed": RANDOM_SEED,
    }

    print(f"图片清单: {image_manifest}")
    print(f"标签清单: {label_manifest}")

    print("-" * 65)

    return selected_files, sample_info


# ============================================================
# 5. SSH Configuration
# ============================================================

def build_ssh_command():
    """
    构建 SSH 命令。

    使用服务器 A 的私钥进行认证。
    """

    return [
        "ssh",
        "-i", SSH_KEY,
        "-p", str(DEST_PORT),
        "-o", "BatchMode=yes",
        "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-o", "StrictHostKeyChecking=yes",
    ]


def check_ssh_connection():
    """
    检查服务器 A 到服务器 B 的免密连接。
    """

    command = build_ssh_command()

    command.extend([
        f"{DEST_USER}@{DEST_HOST}",
        "echo",
        "SSH connection successful",
    ])

    subprocess.run(
        command,
        check=True,
    )


# ============================================================
# 6. Transfer One File
# ============================================================

def transfer_one_file(file_info):
    """
    通过 rsync + SSH 将文件从服务器 A 直传服务器 B。

    不经过第三台服务器中转。
    """

    global processed_files
    global success_files
    global skipped_files
    global failed_files
    global transferred_bytes

    relative_path, source_file, file_size = file_info

    destination_file = (
            DEST_ROOT.rstrip("/")
            + "/"
            + relative_path.as_posix()
    )

    ssh_command = build_ssh_command()

    # rsync -e 接收 SSH 命令字符串
    ssh_command_string = shlex.join(
        ssh_command
    )

    command = [
        "rsync",
        "-a",
        "--mkpath",
        "--partial-dir=.rsync-partial",
        "--protect-args",
        "--human-readable",
        "--itemize-changes",
        "--out-format=%i",
    ]

    # 默认跳过目标端已经存在的文件
    if not OVERWRITE:
        command.append("--ignore-existing")

    if RSYNC_COMPRESS:
        command.append("-z")

    command.extend([
        "-e",
        ssh_command_string,
        "--",
        source_file,
        f"{DEST_USER}@{DEST_HOST}:{destination_file}",
    ])

    last_error = None

    for attempt in range(RETRY_TIMES + 1):

        try:

            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=None,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr.strip()
                    or f"rsync 返回码: {result.returncode}"
                )

            # ------------------------------------------------
            # 判断是否实际传输了文件
            # ------------------------------------------------

            output_lines = [
                line.strip()
                for line in result.stdout.splitlines()
                if line.strip()
            ]

            # rsync itemize 输出中：
            # >f... 表示文件发生了传输
            actually_transferred = any(
                line.startswith(">f")
                for line in output_lines
            )

            # ------------------------------------------------
            # 更新统计
            # ------------------------------------------------

            with lock:

                processed_files += 1

                if actually_transferred:

                    success_files += 1

                    transferred_bytes += file_size

                else:

                    skipped_files += 1

                print_progress()

            return

        except Exception as e:

            last_error = str(e)

            if attempt < RETRY_TIMES:

                import time

                time.sleep(RETRY_INTERVAL)

            else:

                with lock:

                    processed_files += 1

                    failed_files += 1

                    print_progress()

                print(
                    f"\n传输失败: {relative_path}\n"
                    f"原因: {last_error}"
                )


# ============================================================
# 7. Save Summary
# ============================================================

def save_summary(sample_info):
    summary_file = os.path.join(
        MANIFEST_DIR,
        "transfer_summary.txt",
    )

    with open(
            summary_file,
            "w",
            encoding="utf-8",
    ) as f:
        f.write("YOLOv8-seg 数据集传输报告\n")
        f.write("=" * 60 + "\n")

        f.write(
            f"服务器 B: {DEST_USER}@{DEST_HOST}\n"
        )

        f.write(
            f"目标目录: {DEST_ROOT}\n"
        )

        f.write(
            f"随机抽样启用: {ENABLE_TRAIN_SAMPLING}\n"
        )

        f.write(
            f"抽样比例: {TRAIN_SAMPLE_RATIO}\n"
        )

        f.write(
            f"随机种子: {RANDOM_SEED}\n"
        )

        f.write(
            f"训练图片总数: "
            f"{sample_info['total_train_images']}\n"
        )

        f.write(
            f"抽取训练图片: "
            f"{sample_info['selected_train_images']}\n"
        )

        f.write(
            f"匹配训练标签: "
            f"{sample_info['selected_train_labels']}\n"
        )

        f.write(
            f"缺失标签图片: "
            f"{sample_info['missing_labels']}\n"
        )

        f.write("\n")

        f.write(f"扫描文件: {total_files}\n")
        f.write(f"实际传输: {success_files}\n")
        f.write(f"跳过文件: {skipped_files}\n")
        f.write(f"失败文件: {failed_files}\n")

        f.write(
            f"源文件总大小: {sizeof_fmt(total_bytes)}\n"
        )

        f.write(
            f"实际传输大小: {sizeof_fmt(transferred_bytes)}\n"
        )

    print(f"\n传输报告: {summary_file}")


# ============================================================
# 8. Main
# ============================================================

def main():
    global total_files
    global total_bytes

    print("=" * 65)
    print("YOLOv8-seg 数据集随机抽样直传程序")
    print("服务器 A  --->  服务器 B")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. 检查源目录
    # --------------------------------------------------------

    if not os.path.isdir(SOURCE_ROOT):
        raise NotADirectoryError(
            SOURCE_ROOT
        )

    # --------------------------------------------------------
    # 2. 检查 rsync
    # --------------------------------------------------------

    if subprocess.run(
            ["which", "rsync"],
            stdout=subprocess.DEVNULL,
    ).returncode != 0:
        raise RuntimeError(
            "服务器 A 未安装 rsync，请先安装"
        )

    # --------------------------------------------------------
    # 3. 检查 SSH 私钥
    # --------------------------------------------------------

    if not os.path.isfile(SSH_KEY):
        raise FileNotFoundError(
            f"SSH 私钥不存在: {SSH_KEY}"
        )

    # --------------------------------------------------------
    # 4. 检查 rsync 版本
    # --------------------------------------------------------

    version_result = subprocess.run(
        ["rsync", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )

    print(
        version_result.stdout.splitlines()[0]
    )

    # --mkpath 需要较新的 rsync
    # 建议使用 3.2.3 或更高版本

    # --------------------------------------------------------
    # 5. 扫描源数据集
    # --------------------------------------------------------

    print("\n正在扫描服务器 A 的数据集...")

    all_files = get_all_local_files(
        SOURCE_ROOT
    )

    print(
        f"源目录文件总数: {len(all_files)}"
    )

    # --------------------------------------------------------
    # 6. 执行随机抽样
    # --------------------------------------------------------

    selected_files, sample_info = sample_train_dataset(
        all_files
    )

    # --------------------------------------------------------
    # 7. 统计最终传输任务
    # --------------------------------------------------------

    transfer_tasks = []

    for relative_path, file_info in selected_files.items():
        source_file, file_size = file_info

        transfer_tasks.append(
            (
                relative_path,
                source_file,
                file_size,
            )
        )

    transfer_tasks.sort(
        key=lambda item: str(item[0])
    )

    total_files = len(transfer_tasks)

    total_bytes = sum(
        item[2] for item in transfer_tasks
    )

    print("\n" + "=" * 65)
    print("最终传输任务统计")
    print("=" * 65)

    print(f"待传输文件数量: {total_files}")
    print(f"待传输文件大小: {sizeof_fmt(total_bytes)}")

    print(
        f"训练集图片: "
        f"{sample_info['selected_train_images']}"
    )

    print(
        f"训练集标签: "
        f"{sample_info['selected_train_labels']}"
    )

    print(
        f"并发线程数: {MAX_WORKERS}"
    )

    print(
        f"覆盖模式: {OVERWRITE}"
    )

    # --------------------------------------------------------
    # 8. 检查 SSH 连接
    # --------------------------------------------------------

    print("\n正在检查服务器 B SSH 连接...")

    check_ssh_connection()

    print("SSH 免密连接成功！")

    # --------------------------------------------------------
    # 9. 开始传输
    # --------------------------------------------------------

    if not transfer_tasks:
        print("没有需要传输的文件")
        return

    print("\n开始 A -> B 直连传输...\n")

    with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                transfer_one_file,
                task,
            )
            for task in transfer_tasks
        ]

        for future in as_completed(futures):
            future.result()

    # --------------------------------------------------------
    # 10. 最终统计
    # --------------------------------------------------------

    print("\n\n")
    print("=" * 65)
    print("数据集传输完成")
    print("=" * 65)

    print(f"扫描文件: {total_files}")
    print(f"实际传输: {success_files}")
    print(f"跳过文件: {skipped_files}")
    print(f"失败文件: {failed_files}")

    print(
        f"待传输文件总大小: {sizeof_fmt(total_bytes)}"
    )

    print(
        f"实际传输大小: {sizeof_fmt(transferred_bytes)}"
    )

    print(
        f"训练集图片抽取: "
        f"{sample_info['selected_train_images']}"
    )

    print(
        f"训练集标签匹配: "
        f"{sample_info['selected_train_labels']}"
    )

    print("=" * 65)

    # --------------------------------------------------------
    # 11. 保存报告
    # --------------------------------------------------------

    save_summary(sample_info)


# ============================================================
# 1. Configuration
# ============================================================

# -------------------- 服务器 B 配置 --------------------

DEST_HOST = "172.16.50.239"
DEST_USER = "robot-server2"
DEST_PORT = 22

# 服务器 B SSH 私钥配置（这里不需要配置密码）
SSH_KEY = os.path.expanduser("~/.ssh/id_rsa")

# -------------------- 数据集路径 --------------------

# 服务器 A 本地数据集目录
SOURCE_ROOT = (
    "/data/robot_data/datasets/AITotal_SegmentDatabase/wireDatabaseSegment/"
)

# 服务器 B 目标数据集目录
DEST_ROOT = (
    "/home/robot-server2/data/AITotal_SegmentDatabase/wireDatabaseSegment"
)

# -------------------- 随机抽样配置 --------------------

# 是否启用训练集随机抽样
ENABLE_TRAIN_SAMPLING = True

# train 训练集抽样比例
# 0.1 = 10%
# 0.2 = 20%
# 0.3 = 30%
# 0.5 = 50%
TRAIN_SAMPLE_RATIO = 0.6

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\n\n用户中断传输")

        sys.exit(1)

    except Exception as e:

        print(f"\n程序执行失败: {e}")

        sys.exit(1)

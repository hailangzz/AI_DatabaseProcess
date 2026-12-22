"""
创建ssh秘钥：
本地创建公钥
ssh-keygen -t ed25519 -C "server_a_to_server_b"
公钥上传到服务器 B
ssh-copy-id -p 22 robot-server2@172.16.50.239
"""
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# 允许传输的文件后缀
ALLOW_SUFFIXES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".txt",
}

# 并发线程数
MAX_WORKERS = 32

# rsync 参数
RSYNC_COMPRESS = False

# 是否覆盖目标端已存在的文件
# False：跳过
# True：覆盖
OVERWRITE = False

# SSH 私钥
SSH_KEY = os.path.expanduser("~/.ssh/id_rsa")

# ============================================================
# Statistics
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
# Utility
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
        f"| 成功: {success_files} "
        f"| 跳过: {skipped_files} "
        f"| 失败: {failed_files} "
        f"| 传输: {sizeof_fmt(transferred_bytes)} "
        f"| {percent:.2f}%",
        end="",
        flush=True,
    )


# ============================================================
# Scan Local Files
# ============================================================

def scan_source_files(source_root):
    files = []

    for root, _, filenames in os.walk(source_root):

        for filename in filenames:

            suffix = Path(filename).suffix.lower()

            if suffix not in ALLOW_SUFFIXES:
                continue

            full_path = os.path.join(root, filename)

            relative_path = os.path.relpath(
                full_path,
                source_root,
            )

            file_size = os.path.getsize(full_path)

            files.append(
                (
                    full_path,
                    relative_path,
                    file_size,
                )
            )

    return files


# ============================================================
# Transfer One File
# ============================================================

def transfer_one_file(file_info):
    global processed_files
    global success_files
    global skipped_files
    global failed_files
    global transferred_bytes

    source_file, relative_path, file_size = file_info

    # 远程目标路径
    destination_file = (
            DEST_ROOT.rstrip("/")
            + "/"
            + relative_path
    )

    destination_dir = os.path.dirname(
        destination_file
    )

    # SSH 参数
    ssh_command = [
        "ssh",
        "-i", SSH_KEY,
        "-p", str(DEST_PORT),
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=yes",
    ]

    # rsync 参数
    command = [
        "rsync",
        "-a",
        "--protect-args",
        "--partial",
        "--human-readable",
        "--info=stats2",
    ]

    if not OVERWRITE:
        command.append("--ignore-existing")

    if RSYNC_COMPRESS:
        command.append("-z")

    command.extend([
        "-e",
        " ".join(ssh_command),
        "--",
        source_file,
        f"{DEST_USER}@{DEST_HOST}:{destination_file}",
    ])

    try:

        # 创建目标目录
        mkdir_command = [
            "ssh",
            "-i", SSH_KEY,
            "-p", str(DEST_PORT),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            f"{DEST_USER}@{DEST_HOST}",
            "mkdir",
            "-p",
            "--",
            destination_dir,
        ]

        subprocess.run(
            mkdir_command,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )

        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                result.stderr.strip()
            )

        # 默认跳过模式下，检查目标文件是否成功创建。
        check_command = [
            "ssh",
            "-i", SSH_KEY,
            "-p", str(DEST_PORT),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            f"{DEST_USER}@{DEST_HOST}",
            "test",
            "-f",
            destination_file,
        ]

        check_result = subprocess.run(
            check_command,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        if check_result.returncode != 0:
            raise RuntimeError("目标文件不存在，传输未完成")

        # 统计
        with lock:

            processed_files += 1

            success_files += 1

            transferred_bytes += file_size

            print_progress()

    except Exception as e:

        with lock:

            processed_files += 1

            failed_files += 1

            print_progress()

        print(
            f"\n传输失败: {relative_path}\n"
            f"原因: {e}"
        )


# ============================================================
# Main
# ============================================================

def main():
    global total_files
    global total_bytes

    print("=" * 65)
    print("服务器 A -> 服务器 B 直接文件传输")
    print("=" * 65)

    # 检查源目录
    if not os.path.isdir(SOURCE_ROOT):
        raise NotADirectoryError(SOURCE_ROOT)

    # 检查 rsync
    if subprocess.run(
            ["which", "rsync"],
            stdout=subprocess.DEVNULL,
    ).returncode != 0:
        raise RuntimeError("请先安装 rsync")

    # 检查 SSH 私钥
    if not os.path.isfile(SSH_KEY):
        raise FileNotFoundError(
            f"SSH 私钥不存在: {SSH_KEY}"
        )

    print("正在扫描源目录...")

    files = scan_source_files(SOURCE_ROOT)

    total_files = len(files)

    total_bytes = sum(
        item[2] for item in files
    )

    print(f"扫描文件数量: {total_files}")
    print(f"文件总大小: {sizeof_fmt(total_bytes)}")
    print(f"目标服务器: {DEST_USER}@{DEST_HOST}")
    print(f"目标目录: {DEST_ROOT}")
    print(f"并发线程: {MAX_WORKERS}")
    print(f"覆盖模式: {OVERWRITE}")

    if not files:
        print("没有符合条件的文件")
        return

    # 检查 SSH 连接
    subprocess.run(
        [
            "ssh",
            "-i", SSH_KEY,
            "-p", str(DEST_PORT),
            "-o", "BatchMode=yes",
            "-o", "StrictHostKeyChecking=yes",
            f"{DEST_USER}@{DEST_HOST}",
            "echo",
            "SSH connection successful",
        ],
        check=True,
    )

    print("\n开始传输...")

    with ThreadPoolExecutor(
            max_workers=MAX_WORKERS
    ) as executor:

        futures = [
            executor.submit(
                transfer_one_file,
                file_info,
            )
            for file_info in files
        ]

        for future in as_completed(futures):
            future.result()

    print("\n\n")
    print("=" * 65)
    print("传输完成")
    print("=" * 65)

    print(f"扫描文件: {total_files}")
    print(f"成功处理: {success_files}")
    print(f"跳过文件: {skipped_files}")
    print(f"失败文件: {failed_files}")
    print(f"源文件总大小: {sizeof_fmt(total_bytes)}")
    print(f"成功处理文件大小: {sizeof_fmt(transferred_bytes)}")
    print("=" * 65)


# ============================================================
# Configuration
# ============================================================

# 服务器 B 配置
DEST_HOST = "172.16.50.239"
DEST_USER = "robot-server2"
DEST_PORT = 22

# 服务器 A 上的源目录
SOURCE_ROOT = "/data/robot_data/datasets/AITotal_SegmentDatabase/wireDatabaseSegment"

# 服务器 B 上的目标目录
DEST_ROOT = "/home/robot-server2/data/AITotal_SegmentDatabase/wireDatabaseSegment"

if __name__ == "__main__":
    main()

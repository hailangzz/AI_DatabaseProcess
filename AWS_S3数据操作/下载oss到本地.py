#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OSS 指定子目录 -> 本地目录下载工具

仅下载 OSS_PARENT_PREFIX 下 OSS_SUBDIRS 列出的子目录；
保留子目录名称及内部相对目录结构；多线程下载；失败重试；
本地文件大小一致时跳过；先下载到临时文件，成功后再替换正式文件。
"""

import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import oss2

# ============================================================
# 全局统计
# ============================================================

lock = threading.Lock()
success_count = 0
skip_count = 0
failed_count = 0
failed_objects = []


# ============================================================
# OSS 初始化
# ============================================================

def get_oss_bucket():
    """从环境变量读取 OSS AK/SK，并初始化 Bucket。"""
    access_key_id = os.getenv("OSS_ACCESS_KEY_ID")
    access_key_secret = os.getenv("OSS_ACCESS_KEY_SECRET")

    if not access_key_id or not access_key_secret:
        raise RuntimeError(
            "OSS credentials not found. Please set:\n"
            "  OSS_ACCESS_KEY_ID\n"
            "  OSS_ACCESS_KEY_SECRET"
        )

    auth = oss2.Auth(access_key_id, access_key_secret)
    return oss2.Bucket(auth, OSS_ENDPOINT, OSS_BUCKET_NAME)


# ============================================================
# 路径处理
# ============================================================

def normalize_oss_prefix(prefix):
    prefix = prefix.strip("/")
    return f"{prefix}/" if prefix else ""


def build_subdir_prefixes():
    """生成需要下载的 OSS 子目录 prefix。"""
    parent_prefix = normalize_oss_prefix(OSS_PARENT_PREFIX)
    prefixes = []

    for raw_name in OSS_SUBDIRS:
        subdir = str(raw_name).strip().strip("/")
        if not subdir:
            continue
        if "/" in subdir or subdir in (".", ".."):
            raise ValueError(
                f"OSS_SUBDIRS 应填写直接子目录名称，当前值不合法：{subdir}"
            )
        prefixes.append((subdir, f"{parent_prefix}{subdir}/"))

    return prefixes


def build_local_path(oss_key, subdir, subdir_prefix):
    """保留子目录名称和其内部相对路径。"""
    relative_key = oss_key[len(subdir_prefix):]
    return Path(LOCAL_DEST_DIR) / subdir / Path(relative_key)


# ============================================================
# 单个 Object 下载
# ============================================================

def download_object(oss_bucket, oss_key, oss_size, local_path):
    """下载单个 OSS Object 到本地。"""
    global success_count, skip_count, failed_count

    local_path = Path(local_path)
    temp_path = local_path.with_name(local_path.name + ".oss_download.part")

    try:
        local_path.parent.mkdir(parents=True, exist_ok=True)

        # 本地文件存在且大小一致时跳过。
        if not OVERWRITE and local_path.is_file():
            try:
                if local_path.stat().st_size == oss_size:
                    with lock:
                        skip_count += 1
                    print(f"[SKIP] {oss_key}")
                    return True
            except OSError:
                pass

        for attempt in range(MAX_RETRIES):
            try:
                if temp_path.exists():
                    temp_path.unlink()

                print(f"[DOWNLOAD] {oss_key} -> {local_path}")

                oss_bucket.get_object_to_file(oss_key, str(temp_path))

                downloaded_size = temp_path.stat().st_size
                if downloaded_size != oss_size:
                    raise IOError(
                        f"Downloaded size mismatch: expected={oss_size}, "
                        f"actual={downloaded_size}"
                    )

                # 下载完整后再替换正式文件，避免留下不完整文件。
                os.replace(temp_path, local_path)

                with lock:
                    success_count += 1

                print(f"[SUCCESS] {oss_key}")
                return True

            except Exception as e:
                try:
                    if temp_path.exists():
                        temp_path.unlink()
                except OSError:
                    pass

                if attempt < MAX_RETRIES - 1:
                    sleep_time = 2 ** attempt
                    print(
                        f"[RETRY {attempt + 1}/{MAX_RETRIES}] "
                        f"{oss_key} | {e} | sleep {sleep_time}s"
                    )
                    time.sleep(sleep_time)
                else:
                    with lock:
                        failed_count += 1
                        failed_objects.append((oss_key, str(e)))
                    print(f"[FAILED] {oss_key} | {e}")
                    return False

    except Exception as e:
        with lock:
            failed_count += 1
            failed_objects.append((oss_key, f"Local path error: {e}"))
        print(f"[FAILED] {oss_key} | Local path error: {e}")
        return False


# ============================================================
# 主程序
# ============================================================

def main():
    print("=" * 72)
    print("Alibaba Cloud OSS -> Local Download")
    print("=" * 72)
    print(f"OSS endpoint : {OSS_ENDPOINT}")
    print(f"OSS bucket   : {OSS_BUCKET_NAME}")
    print(f"OSS parent   : {OSS_PARENT_PREFIX}")
    print(f"Local dir    : {LOCAL_DEST_DIR}")
    print(f"Workers      : {MAX_WORKERS}")
    print(f"Retries      : {MAX_RETRIES}")
    print(f"Overwrite    : {OVERWRITE}")
    print("Selected subdirectories:")
    for name in OSS_SUBDIRS:
        print(f"  - {name}")
    print("=" * 72)

    if not OSS_SUBDIRS:
        print("[FATAL] OSS_SUBDIRS 为空，没有需要下载的子目录。")
        return

    try:
        oss_bucket = get_oss_bucket()
        subdir_prefixes = build_subdir_prefixes()
        Path(LOCAL_DEST_DIR).mkdir(parents=True, exist_ok=True)
    except Exception as e:
        print(f"[FATAL] Initialization failed: {e}")
        sys.exit(1)

    # 扫描指定子目录中的 Object。
    print("\nScanning selected OSS subdirectories...")
    objects = []
    seen_keys = set()

    try:
        for subdir, subdir_prefix in subdir_prefixes:
            print(f"\n[SCAN] {subdir_prefix}")
            subdir_count = 0

            for obj in oss2.ObjectIterator(oss_bucket, prefix=subdir_prefix):
                if obj.key.endswith("/"):  # 跳过目录 marker
                    continue
                if obj.key in seen_keys:  # 防止重复配置导致重复下载
                    continue

                seen_keys.add(obj.key)
                local_path = build_local_path(
                    obj.key, subdir, subdir_prefix
                )
                objects.append((obj.key, obj.size, local_path))
                subdir_count += 1

            print(f"[SCAN DONE] {subdir}: {subdir_count} objects")

    except Exception as e:
        print(f"[FATAL] Failed to list OSS objects: {e}")
        sys.exit(1)

    total_count = len(objects)
    print(f"\nFound {total_count} objects in selected subdirectories.")

    if total_count == 0:
        print("Nothing to download.")
        return

    # 多线程下载。
    start_time = time.time()
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [
            executor.submit(
                download_object, oss_bucket, oss_key, oss_size, local_path
            )
            for oss_key, oss_size, local_path in objects
        ]

        completed = 0
        for future in as_completed(futures):
            completed += 1
            try:
                future.result()
            except Exception as e:
                print(f"[THREAD ERROR] {e}")

            print(
                f"\nProgress: {completed}/{total_count} "
                f"({completed / total_count * 100:.2f}%)"
            )

    # 统计结果。
    elapsed = time.time() - start_time
    print("\n" + "=" * 72)
    print("Download finished")
    print("=" * 72)
    print(f"Total   : {total_count}")
    print(f"Success : {success_count}")
    print(f"Skip    : {skip_count}")
    print(f"Failed  : {failed_count}")
    print(f"Elapsed : {elapsed:.2f}s")
    if elapsed > 0:
        print(f"Speed   : {total_count / elapsed:.2f} objects/s")

    # 保存失败列表。
    if failed_objects:
        failed_file = Path(LOCAL_DEST_DIR) / "oss_download_failed.txt"
        with failed_file.open("w", encoding="utf-8") as f:
            for key, error in failed_objects:
                f.write(f"{key}\t{error}\n")
        print(f"\nFailed objects saved to: {failed_file}")

    print("=" * 72)


# ============================================================
# 配置
# ============================================================

# ---------- OSS ----------
OSS_ENDPOINT = "https://oss-cn-shenzhen.aliyuncs.com"
OSS_BUCKET_NAME = "robot-ai-platform"

# 所有目标子目录共同的 OSS 父目录。
OSS_PARENT_PREFIX = "datasets/carpet_detection/source/images/"

# 只下载此列表中的直接子目录；填写目录名，不需要写父目录。
OSS_SUBDIRS = [
    "UT-A10XCNH00918F004",
    "UT-A10XCNH00918F018",
    "UT-A10XCNH00918F022",
    "UT-A10XCNH00918F040"
]

# ---------- 本地 ----------
# 下载结果会放在 LOCAL_DEST_DIR/子目录名称/ 下。
LOCAL_DEST_DIR = "/data/database/aws_origin_sample/images/wire_detection/date_20261216"

# ---------- 并发与重试 ----------
MAX_WORKERS = 24
MAX_RETRIES = 3

# False：本地文件存在且大小一致时跳过；否则重新下载。
# True ：无论本地是否存在，都重新下载。
OVERWRITE = False

if __name__ == "__main__":
    main()

import csv
import os
import time
from concurrent.futures import (
    ThreadPoolExecutor,
    wait,
    FIRST_COMPLETED
)

import boto3
from boto3.s3.transfer import TransferConfig
from botocore.config import Config
from tqdm import tqdm


# ============================================================
# 2. S3 Client 配置
# ============================================================

def create_s3_client(max_workers):
    config = Config(
        region_name=AWS_REGION,

        # 连接池数量应大于等于外层下载线程数
        max_pool_connections=max_workers + 10,

        connect_timeout=10,
        read_timeout=60,

        retries={
            "max_attempts": 5,
            "mode": "standard"
        }
    )

    client = boto3.client(
        "s3",
        config=config
    )

    return client


# ============================================================
# 3. S3 URI 解析
# ============================================================

def parse_s3_uri(s3_uri):
    if not s3_uri.startswith("s3://"):
        raise ValueError(
            f"无效的 S3 URI: {s3_uri}"
        )

    s3_path = s3_uri[5:]

    parts = s3_path.split("/", 1)

    bucket = parts[0]

    prefix = (
        parts[1]
        if len(parts) > 1
        else ""
    )

    return bucket, prefix


# ============================================================
# 4. 安全构建本地路径
# ============================================================

def build_local_path(
        local_root,
        s3_key,
        prefix
):
    relative_key = s3_key[len(prefix):]

    relative_key = relative_key.lstrip("/")

    # 防止异常 Key 通过 ../ 越出目标目录
    relative_path = os.path.normpath(relative_key)

    if (
            relative_path in ("", ".")
            or os.path.isabs(relative_path)
            or relative_path == ".."
            or relative_path.startswith(".." + os.sep)
    ):
        raise ValueError(
            f"不安全的 S3 Key 路径: {s3_key}"
        )

    local_path = os.path.abspath(
        os.path.join(
            local_root,
            relative_path
        )
    )

    if os.path.commonpath(
            [local_root, local_path]
    ) != local_root:
        raise ValueError(
            f"本地路径超出目标目录: {s3_key}"
        )

    return local_path


# ============================================================
# 4.1 跨批次按设备 + 日期目录判断是否已下载
# ============================================================

def get_batch_directories(local_base_dir):
    """获取 wire_detection 下所有 date_YYYYMMDD 批次目录。"""

    batch_dirs = []

    if not os.path.isdir(local_base_dir):
        return batch_dirs

    with os.scandir(local_base_dir) as entries:
        for entry in entries:
            if entry.is_dir() and entry.name.startswith("date_"):
                batch_dirs.append(entry.path)

    return batch_dirs


def is_device_date_already_downloaded(
        batch_dirs,
        s3_key,
        prefix,
        date_dir_cache
):
    # S3 相对路径预期结构：
    # 设备名称/采集日期/exist|middle|null/文件名

    relative_key = s3_key[len(prefix):].lstrip("/")
    path_parts = relative_key.split("/")

    if len(path_parts) < 3:
        return False

    device_name = path_parts[0]
    sample_date = path_parts[1]
    cache_key = (device_name, sample_date)

    # 同一设备 + 采集日期只检查一次，检查范围为所有历史批次。
    if cache_key not in date_dir_cache:
        already_exists = False

        for batch_dir in batch_dirs:
            date_dir = os.path.join(
                batch_dir,
                device_name,
                sample_date
            )

            if os.path.isdir(date_dir):
                already_exists = True
                break

        date_dir_cache[cache_key] = already_exists

    return date_dir_cache[cache_key]


# ============================================================
# 5. 单文件下载 Worker
# ============================================================

def download_file_worker(
        task,
        s3_client,
        transfer_config
):
    bucket, s3_key, local_path, file_size = task

    temp_path = local_path + ".part"

    for attempt in range(DOWNLOAD_RETRIES + 1):

        try:

            os.makedirs(
                os.path.dirname(local_path),
                exist_ok=True
            )

            # 清理之前可能遗留的不完整文件
            if os.path.exists(temp_path):
                os.remove(temp_path)

            # 下载到临时文件
            s3_client.download_file(
                Bucket=bucket,
                Key=s3_key,
                Filename=temp_path,
                Config=transfer_config
            )

            # 检查文件大小
            actual_size = os.path.getsize(temp_path)

            if actual_size != file_size:
                raise IOError(
                    f"文件大小不一致: "
                    f"expected={file_size}, "
                    f"actual={actual_size}"
                )

            # 下载成功后再替换正式文件
            os.replace(
                temp_path,
                local_path
            )

            return {
                "success": True,
                "key": s3_key,
                "size": file_size,
                "error": "",
                "attempts": attempt + 1
            }

        except Exception as e:

            if os.path.exists(temp_path):

                try:
                    os.remove(temp_path)
                except OSError:
                    pass

            if attempt < DOWNLOAD_RETRIES:

                time.sleep(
                    1 + attempt * 2
                )

            else:

                return {
                    "success": False,
                    "key": s3_key,
                    "size": file_size,
                    "error": repr(e),
                    "attempts": attempt + 1
                }


# ============================================================
# 6. 主下载程序
# ============================================================

def fast_s3_download(
        s3_uri,
        local_dir,
        max_workers=32,
        max_in_flight=None
):
    start_time = time.perf_counter()

    bucket, prefix = parse_s3_uri(s3_uri)

    local_root = os.path.abspath(local_dir)

    os.makedirs(
        local_root,
        exist_ok=True
    )

    if max_in_flight is None:
        max_in_flight = max_workers * 4

    # --------------------------------------------------------
    # 创建 S3 Client
    # --------------------------------------------------------

    s3_client = create_s3_client(
        max_workers=max_workers
    )

    # 关闭单个文件内部的多线程
    # 统一由外层 ThreadPoolExecutor 控制并发
    transfer_config = TransferConfig(
        use_threads=False
    )

    # --------------------------------------------------------
    # 统计信息
    # --------------------------------------------------------

    stats = {
        "scanned": 0,
        "submitted": 0,
        "success": 0,
        "skipped": 0,
        "skipped_date_dirs": 0,
        "failed": 0,
        "downloaded_bytes": 0,
        "failed_files": []
    }

    pending = set()

    # 一次性获取本地所有历史批次目录，例如 date_20261201、date_20261204。
    # 后续只检查这些批次下的「设备名称/采集日期」目录，不扫描图片文件。
    dedup_root = os.path.abspath(LOCAL_BASE_DIR)
    batch_dirs = get_batch_directories(dedup_root)

    # 缓存每个「设备名称 + 采集日期」是否已存在，避免重复检查目录。
    date_dir_cache = {}

    print(f"跨批次去重根目录: {dedup_root}")
    print(f"发现本地批次目录数量: {len(batch_dirs)}")
    for batch_dir in batch_dirs:
        print(f"  - {os.path.basename(batch_dir)}")

    # --------------------------------------------------------
    # 输出启动信息
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("S3 并行扫描 + 跨批次去重 + 多线程下载程序启动")
    print("=" * 70)

    print(f"S3 URI: {s3_uri}")
    print(f"本地目录: {local_root}")
    print(f"AWS Region: {AWS_REGION}")
    print(f"下载线程数: {max_workers}")
    print(f"最大待处理任务数: {max_in_flight}")
    print(f"S3 分页大小: {PAGE_SIZE}")
    print(f"下载失败额外重试: {DOWNLOAD_RETRIES}")
    print(f"跳过已存在文件: {SKIP_EXISTING}")

    # 只显示代理变量名称，不泄露代理地址或认证信息
    proxy_names = [
        name
        for name in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy"
        )
        if os.environ.get(name)
    ]

    print(
        "代理环境: "
        + (
            ", ".join(proxy_names)
            if proxy_names
            else "未检测到代理环境变量"
        )
    )

    print("=" * 70)

    # --------------------------------------------------------
    # 完成任务回收
    # --------------------------------------------------------

    def collect_completed(done, pbar):

        for future in done:

            pending.remove(future)

            try:

                result = future.result()

            except Exception as e:

                # 防止 Worker 意外抛出未捕获异常
                stats["failed"] += 1

                stats["failed_files"].append({
                    "key": "",
                    "error": repr(e)
                })

                pbar.update(1)

                continue

            if result["success"]:

                stats["success"] += 1

                stats["downloaded_bytes"] += (
                    result["size"]
                )

            else:

                stats["failed"] += 1

                stats["failed_files"].append({
                    "key": result["key"],
                    "error": result["error"]
                })

            pbar.update(1)

            elapsed = max(
                time.perf_counter() - start_time,
                0.001
            )

            speed = (
                    stats["downloaded_bytes"]
                    / elapsed
                    / 1024
                    / 1024
            )

            pbar.set_postfix(
                scanned=stats["scanned"],
                success=stats["success"],
                skipped=stats["skipped"],
                skipped_date=stats["skipped_date_dirs"],
                failed=stats["failed"],
                MB_s=f"{speed:.2f}"
            )

    # --------------------------------------------------------
    # 提交下载任务
    # --------------------------------------------------------

    def submit_task(
            executor,
            task,
            pbar
    ):

        # 控制最大未完成任务数
        # 达到上限时，先等待部分任务完成
        while len(pending) >= max_in_flight:
            done, _ = wait(
                pending,
                return_when=FIRST_COMPLETED
            )

            collect_completed(
                done,
                pbar
            )

        future = executor.submit(
            download_file_worker,
            task,
            s3_client,
            transfer_config
        )

        pending.add(future)

        stats["submitted"] += 1

    # --------------------------------------------------------
    # 开始扫描 + 下载
    # --------------------------------------------------------

    paginator = s3_client.get_paginator(
        "list_objects_v2"
    )

    pagination_config = {
        "PageSize": PAGE_SIZE
    }

    page_count = 0

    last_page_time = time.perf_counter()

    print("\n开始扫描 S3 并提交下载任务...\n")

    with ThreadPoolExecutor(
            max_workers=max_workers
    ) as executor:

        with tqdm(
                desc="S3 下载进度",
                unit="file",
                dynamic_ncols=True,
                disable=not SHOW_PROGRESS
        ) as pbar:

            for page in paginator.paginate(
                    Bucket=bucket,
                    Prefix=prefix,
                    PaginationConfig=pagination_config
            ):

                page_count += 1

                page_start = time.perf_counter()

                contents = page.get(
                    "Contents",
                    []
                )

                page_files = 0

                for obj in contents:

                    s3_key = obj["Key"]

                    file_size = obj["Size"]

                    # 排除目录占位对象
                    if s3_key.endswith("/"):
                        continue

                    stats["scanned"] += 1

                    page_files += 1

                    try:

                        local_path = build_local_path(
                            local_root,
                            s3_key,
                            prefix
                        )

                    except Exception as e:

                        stats["failed"] += 1

                        stats["failed_files"].append({
                            "key": s3_key,
                            "error": repr(e)
                        })

                        continue

                    # ------------------------------------------------
                    # 按设备名称 + 采集日期目录跳过整批样本
                    # ------------------------------------------------

                    if is_device_date_already_downloaded(
                            batch_dirs,
                            s3_key,
                            prefix,
                            date_dir_cache
                    ):
                        stats["skipped_date_dirs"] += 1
                        stats["skipped"] += 1
                        continue

                    # ------------------------------------------------
                    # 检查本地文件是否已经存在
                    # ------------------------------------------------

                    if SKIP_EXISTING and os.path.isfile(
                            local_path
                    ):

                        try:

                            local_size = os.path.getsize(
                                local_path
                            )

                            if local_size == file_size:
                                stats["skipped"] += 1

                                continue

                        except OSError:
                            pass

                    # ------------------------------------------------
                    # 创建下载任务
                    # ------------------------------------------------

                    task = (
                        bucket,
                        s3_key,
                        local_path,
                        file_size
                    )

                    submit_task(
                        executor,
                        task,
                        pbar
                    )

                # ----------------------------------------------------
                # 每页扫描统计
                # ----------------------------------------------------

                page_elapsed = (
                        time.perf_counter() - page_start
                )

                if PRINT_EVERY_PAGE:
                    print(
                        f"[扫描第 {page_count} 页] "
                        f"本页对象: {len(contents)} | "
                        f"有效文件: {page_files} | "
                        f"累计扫描: {stats['scanned']} | "
                        f"已提交: {stats['submitted']} | "
                        f"已跳过: {stats['skipped']} | "
                        f"当前待处理: {len(pending)} | "
                        f"本页处理耗时: {page_elapsed:.2f}s"
                    )

            # --------------------------------------------------------
            # 所有 S3 页面扫描完成
            # --------------------------------------------------------

            scan_finished_time = time.perf_counter()

            scan_elapsed = (
                    scan_finished_time - start_time
            )

            print("\n" + "-" * 70)
            print("S3 文件扫描完成，等待剩余下载任务...")
            print(f"扫描页数: {page_count}")
            print(f"扫描对象数: {stats['scanned']}")
            print(f"提交下载数: {stats['submitted']}")
            print(f"跳过文件数: {stats['skipped']}")
            print(f"扫描阶段耗时: {scan_elapsed:.2f}s")
            print("-" * 70)

            # --------------------------------------------------------
            # 等待全部下载任务完成
            # --------------------------------------------------------

            while pending:
                done, _ = wait(
                    pending,
                    return_when=FIRST_COMPLETED
                )

                collect_completed(
                    done,
                    pbar
                )

    # ============================================================
    # 7. 保存失败记录
    # ============================================================

    failed_log_path = os.path.join(
        local_root,
        FAILED_LOG_NAME
    )

    if stats["failed_files"]:

        with open(
                failed_log_path,
                "w",
                newline="",
                encoding="utf-8-sig"
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "key",
                    "error"
                ]
            )

            writer.writeheader()

            writer.writerows(
                stats["failed_files"]
            )

    else:

        # 本次没有失败，删除旧失败记录，避免误认为是本次失败
        if os.path.exists(failed_log_path):
            os.remove(failed_log_path)

    # ============================================================
    # 8. 最终统计
    # ============================================================

    total_elapsed = (
            time.perf_counter() - start_time
    )

    downloaded_mb = (
            stats["downloaded_bytes"]
            / 1024
            / 1024
    )

    average_speed = (
        downloaded_mb / total_elapsed
        if total_elapsed > 0
        else 0
    )

    print("\n" + "=" * 70)
    print("S3 下载任务全部结束")
    print("=" * 70)

    print(f"扫描对象总数: {stats['scanned']}")
    print(f"提交下载任务: {stats['submitted']}")
    print(f"下载成功数量: {stats['success']}")
    print(f"跳过已有文件/日期目录: {stats['skipped']}")
    print(f"因历史批次中设备日期目录已存在而跳过: {stats['skipped_date_dirs']}")
    print(f"下载失败数量: {stats['failed']}")

    print(f"实际下载数据: {downloaded_mb:.2f} MB")
    print(f"总耗时: {total_elapsed:.2f} 秒")
    print(f"平均下载速度: {average_speed:.2f} MB/s")

    if stats["failed"] > 0:

        print(
            f"\n失败记录已保存: {failed_log_path}"
        )

    else:

        print("\n所有文件处理成功！")

    print("=" * 70)

    return stats


# ============================================================
# 1. 用户配置
# ============================================================


AWS_REGION = "ap-northeast-1"

# 外层下载线程数量
MAX_WORKERS = 32

# 最大待处理 Future 数量
# 例如 MAX_WORKERS=32，则最多同时保留128个任务
MAX_IN_FLIGHT = MAX_WORKERS * 4

# S3 每页扫描数量
PAGE_SIZE = 1000

# 下载失败后的额外重试次数
DOWNLOAD_RETRIES = 2

# 是否跳过本地已存在且大小一致的文件
SKIP_EXISTING = True

# 是否显示每页扫描耗时
PRINT_EVERY_PAGE = True

# 是否显示下载进度条
SHOW_PROGRESS = True

# 失败记录文件
FAILED_LOG_NAME = "s3_download_failed.csv"

S3_TARGET_URI = (
    "s3://robot-ai-platform/datasets/wire_detection/source/images/"
)

# 本次下载批次目录名称，例如 date_20261204
BATCH_DATE_DIR = "date_20261204"

# wire_detection 根目录
LOCAL_BASE_DIR = (
    "/data/database/aws_origin_sample/images/wire_detection"
)

# 本次实际下载目录：wire_detection/date_20261204
LOCAL_SAVE_DIR = os.path.join(
    LOCAL_BASE_DIR,
    BATCH_DATE_DIR
)
# ============================================================
# 9. 程序入口
# ============================================================

if __name__ == "__main__":
    fast_s3_download(
        s3_uri=S3_TARGET_URI,
        local_dir=LOCAL_SAVE_DIR,
        max_workers=MAX_WORKERS,
        max_in_flight=MAX_IN_FLIGHT
    )


import json
import posixpath
import shlex
from pathlib import Path

import paramiko
from paramiko import SSHClient

# ============================================================
# 配置
# ============================================================

IMAGE_SUFFIXES = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
]

# 远程并发复制线程数
MAX_WORKERS = 8


# ============================================================
# 获取远程目录文件
# ============================================================

def get_remote_files(
        ssh,
        remote_path,
        file_type="image"
):
    """
    递归获取远程目录下的文件。

    返回：
        dict:
            {
                文件名主体: 远程完整文件路径
            }

    例如：
        000001.txt -> 000001

    注意：
        当前采用文件名主体进行比较。
        如果同一目录存在重复文件名主体，则报错。
    """

    remote_path = str(remote_path)

    if file_type == "image":

        find_filter = (
            r"\( -iname '*.jpg' "
            r"-o -iname '*.jpeg' "
            r"-o -iname '*.png' "
            r"-o -iname '*.bmp' "
            r"-o -iname '*.webp' \)"
        )

    elif file_type == "txt":

        find_filter = "-iname '*.txt'"

    else:

        raise ValueError(
            "file_type 必须为 image 或 txt"
        )

    # NUL 分隔，避免文件名包含空格时解析错误
    cmd = (
        f"find {shlex.quote(remote_path)} "
        f"-type f {find_filter} "
        f"-printf '%f\\0%p\\0'"
    )

    stdin, stdout, stderr = ssh.exec_command(cmd)

    output = stdout.read()

    error = stderr.read().decode(
        "utf-8",
        errors="replace"
    )

    exit_code = stdout.channel.recv_exit_status()

    if exit_code != 0:
        raise RuntimeError(
            f"远程目录检索失败：{remote_path}\n"
            f"错误信息：{error}"
        )

    file_dict = {}

    items = output.split(b"\0")

    # 文件名与完整路径成对读取
    for i in range(0, len(items) - 1, 2):

        filename = items[i].decode(
            "utf-8",
            errors="replace"
        )

        filepath = items[i + 1].decode(
            "utf-8",
            errors="replace"
        )

        if not filename or not filepath:
            continue

        stem = Path(filename).stem

        # 防止同一目录存在重复文件名主体
        if stem in file_dict:
            raise RuntimeError(
                f"发现重复文件名主体：{stem}\n"
                f"文件 1：{file_dict[stem]}\n"
                f"文件 2：{filepath}\n"
                "请先处理重复文件，避免错误补齐。"
            )

        file_dict[stem] = filepath

    return file_dict


# ============================================================
# 远程批量并发复制文件
# ============================================================

def batch_copy_files(
        ssh,
        copy_pairs,
        max_workers=MAX_WORKERS
):
    """
    在远程服务器内部批量并发复制文件。

    参数：
        ssh:
            SSHClient 对象

        copy_pairs:
            [
                [source_path, destination_path],
                ...
            ]

        max_workers:
            并发线程数

    返回：
        {
            "copied": 成功复制数量,
            "skipped": 已存在跳过数量,
            "failed": 失败数量,
            "errors": 错误列表
        }

    特点：
        1. 一批文件只执行一次 SSH 命令
        2. 文件在远程服务器内部复制
        3. 多线程并发复制
        4. 不覆盖已有目标文件
        5. 使用临时文件，避免复制中断产生半成品
        6. 支持文件路径包含空格
    """

    if not copy_pairs:
        return {
            "copied": 0,
            "skipped": 0,
            "failed": 0,
            "errors": [],
        }

    if max_workers < 1:
        raise ValueError(
            "max_workers 必须大于等于 1"
        )

    # --------------------------------------------------------
    # 远程 Python 批量复制脚本
    # --------------------------------------------------------

    remote_script = r'''
import json
import os
import shutil
import sys
import tempfile

from concurrent.futures import ThreadPoolExecutor


pairs = json.load(sys.stdin)

max_workers = int(sys.argv[1])


def copy_one(pair):

    source_path, destination_path = pair

    parent_dir = os.path.dirname(destination_path)

    if not parent_dir:
        parent_dir = "."

    temp_path = None

    try:

        # 创建目标目录
        os.makedirs(
            parent_dir,
            exist_ok=True
        )

        # 目标文件已经存在，跳过
        if os.path.exists(destination_path):

            return {
                "status": "skipped",
                "source": source_path,
                "destination": destination_path,
            }

        # 在目标目录创建临时文件
        # 确保临时文件和最终文件位于同一文件系统
        fd, temp_path = tempfile.mkstemp(
            prefix=".flatten_tmp_",
            dir=parent_dir
        )

        os.close(fd)

        # 复制文件内容及元数据
        shutil.copy2(
            source_path,
            temp_path
        )

        # 原子创建目标文件，不覆盖已有文件
        try:

            os.link(
                temp_path,
                destination_path
            )

            return {
                "status": "copied",
                "source": source_path,
                "destination": destination_path,
            }

        except FileExistsError:

            return {
                "status": "skipped",
                "source": source_path,
                "destination": destination_path,
            }

    except Exception as e:

        return {
            "status": "failed",
            "source": source_path,
            "destination": destination_path,
            "error": str(e),
        }

    finally:

        # 清理临时文件
        if temp_path and os.path.exists(temp_path):

            try:

                os.remove(temp_path)

            except Exception:

                pass


# ------------------------------------------------------------
# 多线程并发复制
# ------------------------------------------------------------

with ThreadPoolExecutor(
    max_workers=max_workers
) as executor:

    results = list(
        executor.map(
            copy_one,
            pairs
        )
    )


copied = sum(
    1 for r in results
    if r["status"] == "copied"
)

skipped = sum(
    1 for r in results
    if r["status"] == "skipped"
)

failed_results = [
    r for r in results
    if r["status"] == "failed"
]


result = {
    "copied": copied,
    "skipped": skipped,
    "failed": len(failed_results),
    "errors": failed_results,
}


print(
    json.dumps(
        result,
        ensure_ascii=False
    )
)
'''

    # --------------------------------------------------------
    # 一次性发送所有复制任务
    # --------------------------------------------------------

    payload = json.dumps(
        copy_pairs,
        ensure_ascii=False
    )

    command = (
            "python3 -c "
            + shlex.quote(remote_script)
            + " "
            + str(max_workers)
    )

    stdin, stdout, stderr = ssh.exec_command(
        command
    )

    # 一次性发送全部任务
    stdin.write(payload)

    stdin.flush()

    # 告知远程程序输入已经结束
    stdin.channel.shutdown_write()

    # 等待远程程序执行结束
    output = stdout.read().decode(
        "utf-8",
        errors="replace"
    )

    error = stderr.read().decode(
        "utf-8",
        errors="replace"
    )

    exit_code = stdout.channel.recv_exit_status()

    if exit_code != 0:
        raise RuntimeError(
            "远程批量复制执行失败：\n"
            f"{error}"
        )

    try:

        result = json.loads(output)

    except json.JSONDecodeError:

        raise RuntimeError(
            "远程复制结果解析失败：\n"
            f"stdout：{output}\n"
            f"stderr：{error}"
        )

    return result


# ============================================================
# 打印复制结果
# ============================================================

def print_copy_result(
        direction,
        result
):
    """
    打印批量复制结果。
    """

    print(
        f"\n[{direction}] 复制完成"
    )

    print(
        f"成功复制：{result['copied']}"
    )

    print(
        f"已存在跳过：{result['skipped']}"
    )

    print(
        f"复制失败：{result['failed']}"
    )

    if result["errors"]:

        print("\n失败文件列表：")

        for item in result["errors"]:
            print(
                f"源文件：{item['source']}"
            )

            print(
                f"目标文件：{item['destination']}"
            )

            print(
                f"错误信息：{item.get('error', '')}"
            )

            print("-" * 40)


# ============================================================
# 双向补齐两个远程目录
# ============================================================

def flatten_remote_datasets(
        remote_path_a,
        remote_path_b,
        hostname,
        username,
        password,
        file_type="txt",
        port=22,
        max_workers=MAX_WORKERS,
):
    """
    将两个远程数据集目录进行双向补齐。

    A 缺失的文件，从 B 复制到 A。
    B 缺失的文件，从 A 复制到 B。

    只复制缺失文件，不覆盖已有文件。

    支持：
        image
        txt

    返回：
        补齐统计信息
    """

    remote_path_a = str(remote_path_a)

    remote_path_b = str(remote_path_b)

    print("\n" + "=" * 60)

    print("开始执行远程数据集双向补齐")

    print("=" * 60)

    print(f"\n数据集 A：{remote_path_a}")

    print(f"数据集 B：{remote_path_b}")

    print(f"\n文件类型：{file_type}")

    print(
        f"并发线程数：{max_workers}"
    )

    # --------------------------------------------------------
    # SSH 连接
    # --------------------------------------------------------

    ssh = SSHClient()

    ssh.set_missing_host_key_policy(
        paramiko.AutoAddPolicy()
    )

    try:

        print(
            f"\n正在连接服务器 {hostname} ..."
        )

        ssh.connect(
            hostname=hostname,
            port=port,
            username=username,
            password=password,
            timeout=10,
            banner_timeout=30,
            auth_timeout=30,
            look_for_keys=False,
            allow_agent=False,
        )

        print("服务器连接成功")

        # ----------------------------------------------------
        # 获取目录 A 文件
        # ----------------------------------------------------

        print("\n正在扫描数据集 A ...")

        files_a = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_a,
            file_type=file_type,
        )

        print(
            f"数据集 A 文件数量：{len(files_a)}"
        )

        # ----------------------------------------------------
        # 获取目录 B 文件
        # ----------------------------------------------------

        print("\n正在扫描数据集 B ...")

        files_b = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_b,
            file_type=file_type,
        )

        print(
            f"数据集 B 文件数量：{len(files_b)}"
        )

        # ----------------------------------------------------
        # 计算文件差异
        # ----------------------------------------------------

        only_a = set(files_a) - set(files_b)

        only_b = set(files_b) - set(files_a)

        same_files = set(files_a) & set(files_b)

        print("\n" + "=" * 60)

        print("补齐前统计")

        print("=" * 60)

        print(
            f"A 独有文件：{len(only_a)}"
        )

        print(
            f"B 独有文件：{len(only_b)}"
        )

        print(
            f"两边共有文件：{len(same_files)}"
        )

        # ----------------------------------------------------
        # 创建目标目录
        # ----------------------------------------------------

        mkdir_cmd = (
            f"mkdir -p "
            f"{shlex.quote(remote_path_a)} "
            f"{shlex.quote(remote_path_b)}"
        )

        stdin, stdout, stderr = ssh.exec_command(
            mkdir_cmd
        )

        error = stderr.read().decode(
            "utf-8",
            errors="replace"
        )

        exit_code = stdout.channel.recv_exit_status()

        if exit_code != 0:
            raise RuntimeError(
                f"创建目标目录失败：{error}"
            )

        # ----------------------------------------------------
        # A -> B
        # 将 A 独有文件复制到 B
        # ----------------------------------------------------

        print("\n开始执行 A -> B 批量补齐")

        pairs_a_to_b = []

        for stem in sorted(only_a):
            source_path = files_a[stem]

            filename = posixpath.basename(
                source_path
            )

            destination_path = posixpath.join(
                remote_path_b,
                filename
            )

            pairs_a_to_b.append(
                [
                    source_path,
                    destination_path
                ]
            )

        print(
            f"A -> B 待复制文件数量："
            f"{len(pairs_a_to_b)}"
        )

        result_a_to_b = batch_copy_files(
            ssh=ssh,
            copy_pairs=pairs_a_to_b,
            max_workers=max_workers,
        )

        copied_a_to_b = result_a_to_b["copied"]

        print_copy_result(
            "A -> B",
            result_a_to_b
        )

        # ----------------------------------------------------
        # B -> A
        # 将 B 独有文件复制到 A
        # ----------------------------------------------------

        print("\n开始执行 B -> A 批量补齐")

        pairs_b_to_a = []

        for stem in sorted(only_b):
            source_path = files_b[stem]

            filename = posixpath.basename(
                source_path
            )

            destination_path = posixpath.join(
                remote_path_a,
                filename
            )

            pairs_b_to_a.append(
                [
                    source_path,
                    destination_path
                ]
            )

        print(
            f"B -> A 待复制文件数量："
            f"{len(pairs_b_to_a)}"
        )

        result_b_to_a = batch_copy_files(
            ssh=ssh,
            copy_pairs=pairs_b_to_a,
            max_workers=max_workers,
        )

        copied_b_to_a = result_b_to_a["copied"]

        print_copy_result(
            "B -> A",
            result_b_to_a
        )

        # ----------------------------------------------------
        # 最终验证
        # ----------------------------------------------------

        print(
            "\n正在重新扫描两个目录，验证补齐结果 ..."
        )

        final_a = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_a,
            file_type=file_type,
        )

        final_b = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_b,
            file_type=file_type,
        )

        final_only_a = (
                set(final_a) - set(final_b)
        )

        final_only_b = (
                set(final_b) - set(final_a)
        )

        # ----------------------------------------------------
        # 输出最终结果
        # ----------------------------------------------------

        print("\n" + "=" * 60)

        print("双向补齐完成")

        print("=" * 60)

        print(
            f"A -> B 成功复制数量："
            f"{copied_a_to_b}"
        )

        print(
            f"B -> A 成功复制数量："
            f"{copied_b_to_a}"
        )

        print(
            f"最终 A 文件数量：{len(final_a)}"
        )

        print(
            f"最终 B 文件数量：{len(final_b)}"
        )

        print(
            f"最终 A 独有文件："
            f"{len(final_only_a)}"
        )

        print(
            f"最终 B 独有文件："
            f"{len(final_only_b)}"
        )

        if not final_only_a and not final_only_b:

            print(
                "\n验证成功：两个目录文件名已完全一致"
            )

        else:

            print(
                "\n警告：补齐后仍存在文件名差异"
            )

            if final_only_a:

                print("\n最终仅 A 存在：")

                for filename in sorted(final_only_a):
                    print(filename)

            if final_only_b:

                print("\n最终仅 B 存在：")

                for filename in sorted(final_only_b):
                    print(filename)

        return {
            "copied_a_to_b": copied_a_to_b,
            "copied_b_to_a": copied_b_to_a,
            "final_a_count": len(final_a),
            "final_b_count": len(final_b),
            "final_only_a_count": len(final_only_a),
            "final_only_b_count": len(final_only_b),
            "success": (
                    not final_only_a
                    and not final_only_b
            ),
        }

    finally:

        ssh.close()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    # --------------------------------------------------------
    # SSH 配置
    # --------------------------------------------------------

    hostname = "172.16.50.229"

    username = "robot-server"

    # 建议使用环境变量或 SSH 密钥，不要将密码写入代码
    password = "black@box"

    # --------------------------------------------------------
    # 数据集 A：服务器上的第一个目录
    # --------------------------------------------------------

    remote_path_a = (
        "/data/robot_data/datasets/"
        "AITotal_SegmentDatabase/"
        "carpetDatabaseSegment/"
        "labels/train"
    )

    # --------------------------------------------------------
    # 数据集 B：服务器上的第二个目录
    # --------------------------------------------------------

    remote_path_b = (
        "/home/robot-server/data/"
        "AITotal_SegmentDatabase/"
        "carpetDatabaseSegment/"
        "labels/train"
    )

    # --------------------------------------------------------
    # 文件类型
    # --------------------------------------------------------

    file_type = "txt"

    # --------------------------------------------------------
    # 并发线程数
    # --------------------------------------------------------

    max_workers = 8

    # --------------------------------------------------------
    # 执行双向补齐
    # --------------------------------------------------------

    result = flatten_remote_datasets(
        remote_path_a=remote_path_a,
        remote_path_b=remote_path_b,
        hostname=hostname,
        username=username,
        password=password,
        file_type=file_type,
        max_workers=max_workers,
    )

    print("\n最终返回结果：")

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=4
        )
    )

    # ========================================================
    # 如果需要补齐 images/train
    # 可以将上面的调用复制一份，修改以下参数
    # ========================================================

    remote_path_a = (
        "/data/robot_data/datasets/"
        "AITotal_SegmentDatabase/"
        "carpetDatabaseSegment/"
        "images/train"
    )

    remote_path_b = (
        "/home/robot-server/data/"
        "AITotal_SegmentDatabase/"
        "carpetDatabaseSegment/"
        "images/train"
    )

    file_type = "image"

    result = flatten_remote_datasets(
        remote_path_a=remote_path_a,
        remote_path_b=remote_path_b,
        hostname=hostname,
        username=username,
        password=password,
        file_type=file_type,
        max_workers=8,
    )

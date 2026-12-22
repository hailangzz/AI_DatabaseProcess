from pathlib import Path

import paramiko
from paramiko import SSHClient

# ============================================================
# 配置
# ============================================================

# 图像后缀
IMAGE_SUFFIXES = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
]


# ============================================================
# 获取远程目录文件名集合
# ============================================================

def get_remote_files(
        ssh,
        remote_path,
        file_type="image"
):
    """
    获取远程服务器指定目录下的文件名集合。

    参数：
        ssh: SSHClient 对象
        remote_path: 远程目录路径
        file_type: image 或 txt

    返回：
        set，文件名集合，不包含后缀
    """

    if file_type == "image":

        suffix_pattern = r"\.(jpg|jpeg|png|bmp|webp)$"

    elif file_type == "txt":

        suffix_pattern = r"\.txt$"

    else:

        raise ValueError(
            "file_type 必须为 image 或 txt"
        )

    # 使用 find 递归检索文件
    cmd = (
        f"find {remote_path!r} -type f "
        f"-regextype posix-extended "
        f"-iregex '.*{suffix_pattern}' "
        f"-printf '%f\\n'"
    )

    stdin, stdout, stderr = ssh.exec_command(cmd)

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
            f"远程目录检索失败：{remote_path}\n"
            f"错误信息：{error}"
        )

    file_set = set()

    for filename in output.splitlines():
        stem = Path(filename).stem

        file_set.add(stem)

    return file_set


# ============================================================
# 比较两个远程目录
# ============================================================

def compare_remote_directories(
        remote_path_a,
        remote_path_b,
        hostname,
        username,
        password,
        file_type="image",
        port=22,
):
    """
    比较远程服务器两个目录中的文件名差异。

    返回：
        {
            "path_a_count": ...,
            "path_b_count": ...,
            "same_count": ...,
            "only_a_count": ...,
            "only_b_count": ...,
            "only_a_files": ...,
            "only_b_files": ...
        }
    """

    print("\n" + "=" * 60)

    print(
        f"开始比较远程目录文件：{file_type}"
    )

    print("=" * 60)

    print(f"\n目录 A：{remote_path_a}")

    print(f"目录 B：{remote_path_b}")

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

        print("\n正在检索目录 A ...")

        files_a = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_a,
            file_type=file_type,
        )

        print(
            f"目录 A 文件数量：{len(files_a)}"
        )

        # ----------------------------------------------------
        # 获取目录 B 文件
        # ----------------------------------------------------

        print("\n正在检索目录 B ...")

        files_b = get_remote_files(
            ssh=ssh,
            remote_path=remote_path_b,
            file_type=file_type,
        )

        print(
            f"目录 B 文件数量：{len(files_b)}"
        )

        # ----------------------------------------------------
        # 文件名差异比较
        # ----------------------------------------------------

        same_files = files_a & files_b

        only_a_files = files_a - files_b

        only_b_files = files_b - files_a

        # ----------------------------------------------------
        # 输出结果
        # ----------------------------------------------------

        print("\n" + "=" * 60)

        print("文件名对比结果")

        print("=" * 60)

        print(
            f"目录 A 文件数量：{len(files_a)}"
        )

        print(
            f"目录 B 文件数量：{len(files_b)}"
        )

        print(
            f"两边共有文件数量：{len(same_files)}"
        )

        print(
            f"仅目录 A 存在：{len(only_a_files)}"
        )

        print(
            f"仅目录 B 存在：{len(only_b_files)}"
        )

        # # ----------------------------------------------------
        # # 输出目录 A 独有文件
        # # ----------------------------------------------------
        #
        # if only_a_files:
        #
        #     print("\n仅目录 A 存在的文件：")
        #
        #     for filename in sorted(only_a_files):
        #         print(filename)
        #
        # # ----------------------------------------------------
        # # 输出目录 B 独有文件
        # # ----------------------------------------------------
        #
        # if only_b_files:
        #
        #     print("\n仅目录 B 存在的文件：")
        #
        #     for filename in sorted(only_b_files):
        #         print(filename)

        # ----------------------------------------------------
        # 返回结果
        # ----------------------------------------------------

        return {
            "path_a_count": len(files_a),
            "path_b_count": len(files_b),
            "same_count": len(same_files),
            "only_a_count": len(only_a_files),
            "only_b_count": len(only_b_files),
            "only_a_files": sorted(only_a_files),
            "only_b_files": sorted(only_b_files),
        }

    finally:

        ssh.close()


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    # --------------------------------------------------------
    # 远程服务器配置
    # --------------------------------------------------------

    hostname = "172.16.50.229"

    username = "robot-server"

    password = "black@box"

    """
    # 模型训练数据集
        carpetDatabaseSegment/
        liquidDatabaseSegment/
        plasticbagDatabaseSegment/
        wireDatabaseSegment/
    """
    # --------------------------------------------------------
    # 远程目录 A
    # --------------------------------------------------------

    remote_path_a = (
        "/data/robot_data/datasets/AITotal_SegmentDatabase/"
        "carpetDatabaseSegment//"
        "labels/train"
    )

    # --------------------------------------------------------
    # 远程目录 B
    # --------------------------------------------------------

    remote_path_b = (
        "/home/robot-server/data/AITotal_SegmentDatabase/"
        "carpetDatabaseSegment//"
        "labels/train"
    )

    # --------------------------------------------------------
    # 文件类型
    # --------------------------------------------------------

    file_type = "txt"

    # image 或 txt
    # --------------------------------------------------------

    result = compare_remote_directories(
        remote_path_a=remote_path_a,
        remote_path_b=remote_path_b,
        hostname=hostname,
        username=username,
        password=password,
        file_type=file_type,
    )

    # # --------------------------------------------------------
    # # 远程目录 A
    # # --------------------------------------------------------
    #
    # remote_path_a = (
    #     "/data/robot_data/datasets/AITotal_SegmentDatabase/"
    #     "carpetDatabaseSegment//"
    #     "images/train"
    # )
    #
    # # --------------------------------------------------------
    # # 远程目录 B
    # # --------------------------------------------------------
    #
    # remote_path_b = (
    #     "/home/robot-server/data/AITotal_SegmentDatabase/"
    #     "carpetDatabaseSegment//"
    #     "images/train"
    # )
    #
    # # --------------------------------------------------------
    # # 文件类型
    # # --------------------------------------------------------
    #
    # file_type = "image"
    #
    # # image 或 txt
    # # --------------------------------------------------------
    #
    # result = compare_remote_directories(
    #     remote_path_a=remote_path_a,
    #     remote_path_b=remote_path_b,
    #     hostname=hostname,
    #     username=username,
    #     password=password,
    #     file_type=file_type,
    # )

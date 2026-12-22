from datetime import datetime
from pathlib import Path

import paramiko
from paramiko import SSHClient

# 图像后缀
IMAGE_SUFFIXES = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
]


def get_local_files(
        local_path,
        file_type="image"
):
    """
    获取本地文件名集合
    """
    path = Path(local_path)

    file_set = set()

    if file_type == "image":
        suffixes = IMAGE_SUFFIXES

    elif file_type == "txt":
        suffixes = [".txt"]

    else:
        raise ValueError("file_type 必须为 image 或 txt")

    for suffix in suffixes:
        for file_path in path.rglob(f"*{suffix}"):
            file_set.add(file_path.stem)

    return file_set


def get_remote_files(
        ssh,
        remote_path,
        file_type="image"
):
    """
    获取远程文件名集合
    """
    if file_type == "image":

        cmd = (
            f'find "{remote_path}" -type f | '
            f'grep -Ei "\\\\.(jpg|jpeg|png|bmp|webp)$"'
        )

    elif file_type == "txt":

        cmd = (
            f'find "{remote_path}" -type f | '
            f'grep -Ei "\\\\.txt$"'
        )

    else:
        raise ValueError("file_type 必须为 image 或 txt")

    stdin, stdout, stderr = ssh.exec_command(cmd)

    files = stdout.read().decode().splitlines()

    file_set = set()

    for file in files:
        stem = Path(file).stem
        file_set.add(stem)

    return file_set


def save_difference_report(
        local_path,
        remote_path,
        local_files,
        remote_files,
        same_files,
        only_local,
        only_remote,
        file_type="image",
        report_dir=None
):
    """
    保存本地与远程文件名称报告

    A：本地文件夹
    B：远程文件夹

    输出三个文件：
        1. common_files：A、B共有文件
        2. only_A_files：A独有文件
        3. only_B_files：B独有文件
    """

    local_path = Path(local_path)

    # 默认保存到本地数据目录的上一级目录
    # 避免报告文件被后续扫描误认为数据文件
    if report_dir is None:
        report_dir = local_path.parent

    report_dir = Path(report_dir)

    # 创建报告目录
    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 三个报告文件路径
    common_report_path = (
            report_dir /
            f"common_files_{timestamp}.txt"
    )

    only_A_report_path = (
            report_dir /
            f"only_A_files_{timestamp}.txt"
    )

    only_B_report_path = (
            report_dir /
            f"only_B_files_{timestamp}.txt"
    )

    def write_report(
            report_path,
            title,
            file_set
    ):
        """
        写入单个文件名称报告
        """
        with open(
                report_path,
                "w",
                encoding="utf-8"
        ) as f:

            f.write("=" * 60 + "\n")
            f.write(f"{title}\n")
            f.write("=" * 60 + "\n\n")

            f.write(
                f"生成时间："
                f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            )

            f.write(f"文件类型：{file_type}\n")
            f.write(f"本地目录 A：{local_path}\n")
            f.write(f"远程目录 B：{remote_path}\n\n")

            f.write(f"本地文件数量 A：{len(local_files)}\n")
            f.write(f"远程文件数量 B：{len(remote_files)}\n")
            f.write(f"当前报告文件数量：{len(file_set)}\n\n")

            f.write("-" * 60 + "\n")
            f.write("文件名称列表\n")
            f.write("-" * 60 + "\n\n")

            if file_set:
                for name in sorted(file_set):
                    f.write(name + "\n")
            else:
                f.write("无\n")

    # 保存共有文件
    write_report(
        report_path=common_report_path,
        title="A 与 B 共有文件名称",
        file_set=same_files
    )

    # 保存 A 独有文件（本地独有）
    write_report(
        report_path=only_A_report_path,
        title="A 独有文件名称（仅本地存在）",
        file_set=only_local
    )

    # 保存 B 独有文件（远程独有）
    write_report(
        report_path=only_B_report_path,
        title="B 独有文件名称（仅远程存在）",
        file_set=only_remote
    )

    print("\n===== 文件名称报告已保存 =====")
    print(f"A、B共有文件：{common_report_path}")
    print(f"A独有文件：{only_A_report_path}")
    print(f"B独有文件：{only_B_report_path}")

    return {
        "common_report_path": str(common_report_path),
        "only_A_report_path": str(only_A_report_path),
        "only_B_report_path": str(only_B_report_path),
    }


def compare_local_and_remote(
        local_path,
        remote_path,
        hostname,
        username,
        password,
        file_type="image",
        port=22,
):
    print(f"\n===== 开始检查 {file_type} 文件 =====\n")

    # 获取本地文件
    local_files = get_local_files(
        local_path,
        file_type
    )

    print(f"本地文件数量: {len(local_files)}")

    # SSH连接
    ssh = SSHClient()

    ssh.set_missing_host_key_policy(
        paramiko.AutoAddPolicy()
    )

    print(f"\n正在连接服务器 {hostname} ...")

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

    try:
        # 获取远程文件
        remote_files = get_remote_files(
            ssh,
            remote_path,
            file_type
        )

        print(f"远程文件数量: {len(remote_files)}")

        # 同名文件
        same_files = local_files & remote_files

        # 本地独有
        only_local = local_files - remote_files

        # 远程独有
        only_remote = remote_files - local_files

        print("\n===== 对比结果 =====\n")

        print(f"同名文件数量: {len(same_files)}")

        print(f"仅本地存在文件数量: {len(only_local)}")

        print(f"仅远程存在文件数量: {len(only_remote)}")

        # 保存共有文件和双方独有文件名称报告
        report_paths = save_difference_report(
            local_path=local_path,
            remote_path=remote_path,
            local_files=local_files,
            remote_files=remote_files,
            same_files=same_files,
            only_local=only_local,
            only_remote=only_remote,
            file_type=file_type
        )

    finally:
        ssh.close()

    return {
        "local_count": len(local_files),
        "remote_count": len(remote_files),
        "same_count": len(same_files),
        "only_local_count": len(only_local),
        "only_remote_count": len(only_remote),
    }


if __name__ == "__main__":
    hostname = "172.16.50.229"
    username = "robot-server"
    password = "black@box"

    # 本地路径
    # local_path = "/data/database/coco2017_non_person/images"
    # local_path = "/data/database/AITotal_SegmentDatabase/wireDatabaseSegment/date_20260825/labels/train"

    # 远程路径
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/wireDatabaseSegment_all_database/images/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/wireDatabaseSegment/labels/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/personDatabaseSegment/images/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/personDatabaseSegment/labels/train"

    # 临时立牌底盘
    # local_path = "/data/database/AITotal_SegmentDatabase/standbaseDatabaseSegment/date_20261030/labels/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/standbaseDatabaseSegment/labels/train"

    # 玻璃障碍物
    # local_path = "/data/database/AITotal_SegmentDatabase/glassobstacleDatabaseSegment/date_20261120/labels/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/glassobstacleDatabaseSegment/labels/train"

    # 塑料袋检测
    # local_path = "/data/database/AITotal_SegmentDatabase/plasticbagDatabaseSegment/date_20260825/labels/train"
    # remote_path = "/data/robot_data/datasets/AITotal_SegmentDatabase/plasticbagDatabaseSegment/labels/train"

    # # 液体检测
    # local_path = "/home/chenkejing/database/AITotal_SegmentDatabase/liquidDatabaseSegment/labels/train"
    # remote_path = "/data/robot_data/datasets/AITotal_SegmentDatabase/liquidDatabaseSegment/labels/train"

    # # 线材检测
    # local_path = "/data/database/AITotal_SegmentDatabase/wireDatabaseSegment/date_20260825/labels/train"
    # remote_path = "/data/robot_data/datasets/AITotal_SegmentDatabase/wireDatabaseSegment/labels/train"

    # compare_local_and_remote(local_path=local_path, remote_path=remote_path, hostname=hostname, username=username,
    #                          password=password,
    #                          file_type="txt",  # image 或 txt
    #                          )

    # 线材检测
    local_path = "/data/database/AITotal_SegmentDatabase/wireDatabaseSegment/date_20261204/images"
    remote_path = "/data/robot_data/datasets/AITotal_SegmentDatabase/wireDatabaseSegment/images/train"
    # remote_path = "/home/robot-server/data/AITotal_SegmentDatabase/carpetDatabaseSegment/images/train"

    compare_local_and_remote(local_path=local_path, remote_path=remote_path, hostname=hostname, username=username,
                             password=password,
                             file_type="image",  # image 或 txt
                             )

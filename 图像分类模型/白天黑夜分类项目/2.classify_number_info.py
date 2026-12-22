import csv
from collections import Counter
from pathlib import Path


def analyze_period_predictions(
        input_txt: str,
        output_txt: str = None,
):
    """
    读取图像昼夜分类结果文件，统计各类别数量及占比。

    输入文件格式：
    image_path period raw_label confidence status

    字段之间使用制表符分隔。
    """

    input_path = Path(input_txt)

    if not input_path.is_file():
        raise FileNotFoundError(
            f"分类结果文件不存在: {input_path}"
        )

    # 统计数据
    period_counter = Counter()
    raw_label_counter = Counter()
    status_counter = Counter()

    total_count = 0

    # 读取分类结果
    with input_path.open(
            "r",
            encoding="utf-8",
            newline=""
    ) as f:

        reader = csv.DictReader(
            f,
            delimiter="\t"
        )

        for row in reader:
            total_count += 1

            period = row.get("period", "unknown").strip()
            raw_label = row.get("raw_label", "unknown").strip()
            status = row.get("status", "unknown").strip()

            period_counter[period] += 1
            raw_label_counter[raw_label] += 1
            status_counter[status] += 1

    if total_count == 0:
        print("分类结果文件中没有有效记录")
        return

    # 生成统计报告
    report_lines = []

    report_lines.append("=" * 50)
    report_lines.append("图像昼夜分类统计报告")
    report_lines.append("=" * 50)

    report_lines.append(
        f"分类结果文件: {input_path}"
    )

    report_lines.append(
        f"图像总数量: {total_count}"
    )

    report_lines.append("")
    report_lines.append("一、合并后的时间段分类统计")
    report_lines.append("-" * 50)

    for period in ["day", "night", "unknown"]:
        count = period_counter.get(period, 0)
        ratio = count / total_count * 100

        report_lines.append(
            f"{period:<12} 数量: {count:<8} 占比: {ratio:.2f}%"
        )

    # 其他可能出现的类别
    other_periods = (
            set(period_counter.keys())
            - {"day", "night", "unknown"}
    )

    for period in sorted(other_periods):
        count = period_counter[period]
        ratio = count / total_count * 100

        report_lines.append(
            f"{period:<12} 数量: {count:<8} 占比: {ratio:.2f}%"
        )

    report_lines.append("")
    report_lines.append("二、模型原始类别统计")
    report_lines.append("-" * 50)

    for label, count in raw_label_counter.most_common():
        ratio = count / total_count * 100

        report_lines.append(
            f"{label:<20} 数量: {count:<8} 占比: {ratio:.2f}%"
        )

    report_lines.append("")
    report_lines.append("三、预测状态统计")
    report_lines.append("-" * 50)

    for status, count in status_counter.most_common():
        ratio = count / total_count * 100

        report_lines.append(
            f"{status:<20} 数量: {count:<8} 占比: {ratio:.2f}%"
        )

    # 成功预测数量
    success_count = status_counter.get("ok", 0)
    error_count = total_count - success_count

    report_lines.append("")
    report_lines.append("四、预测总体情况")
    report_lines.append("-" * 50)

    report_lines.append(
        f"预测成功数量: {success_count}"
    )

    report_lines.append(
        f"预测异常数量: {error_count}"
    )

    report_lines.append(
        f"预测成功率: {success_count / total_count * 100:.2f}%"
    )

    report_lines.append("=" * 50)

    report = "\n".join(report_lines)

    # 控制台输出
    print(report)

    # 保存统计报告
    if output_txt is None:
        output_path = input_path.parent / "period_statistics.txt"
    else:
        output_path = Path(output_txt)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        report,
        encoding="utf-8"
    )

    print(f"\n统计报告已保存: {output_path}")


if __name__ == "__main__":
    analyze_period_predictions(
        input_txt="/data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases/wait_Awaiting_manual_reviewwen_period_predictions.txt",
        output_txt="/data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases/period_statistics.txt",
    )

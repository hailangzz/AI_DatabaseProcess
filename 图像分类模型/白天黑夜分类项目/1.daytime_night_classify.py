import argparse
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from ultralytics import YOLO

# Hugging Face 模型
MODEL_REPO = "dronefreak/bdd100k-period-yolov8n-cls"
MODEL_FILENAME = "best.pt"

# 支持的图像格式
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


def collect_images(input_dir):
    """递归读取目录下所有图像，并过滤无法读取的图像。"""
    input_dir = Path(input_dir)

    image_paths = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    valid_images = []
    invalid_images = []

    for path in tqdm(image_paths, desc="检查图像"):
        try:
            with Image.open(path) as img:
                img.verify()
            valid_images.append(path)
        except Exception:
            invalid_images.append(path)

    print(f"发现图像: {len(image_paths)}")
    print(f"有效图像: {len(valid_images)}")
    print(f"损坏图像: {len(invalid_images)}")

    return valid_images, invalid_images


def normalize_period(raw_label):
    """
    将 BDD100K 原始类别转换为 day/night/unknown。
    """
    label = raw_label.lower().strip()

    # if label in {"daytime", "day", "dawn or dusk", "dawn/dusk"}:
    #     return "day"
    # if label == "night":
    #     return "night"
    if label in {"daytime", "day"}:
        return "day"

    if label in {"night", "dawn or dusk", "dawn/dusk"}:
        return "night"

    return "unknown"


def predict_one_result(result, model):
    """解析单张图像的分类结果。"""
    probs = result.probs

    class_id = int(probs.top1)
    confidence = float(probs.top1conf)

    raw_label = model.names[class_id]
    period = normalize_period(raw_label)

    return period, raw_label, confidence


def main():
    parser = argparse.ArgumentParser(
        description="BDD100K Period 白天/夜间批量分类"
    )

    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="待预测图像目录"
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="结果 TXT 文件路径"
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=32,
        help="批量推理大小"
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="推理设备，例如 0、0,1 或 cpu"
    )

    args = parser.parse_args()

    input_dir = Path(args.input).resolve()

    if not input_dir.is_dir():
        raise FileNotFoundError(
            f"输入目录不存在: {input_dir}"
        )

    output_path = (
        Path(args.output).resolve()
        if args.output
        else input_dir / "period_predictions.txt"
    )

    # 自动选择 GPU 或 CPU
    device = args.device

    if device is None:
        device = "0" if torch.cuda.is_available() else "cpu"

    print(f"输入目录: {input_dir}")
    print(f"输出文件: {output_path}")
    print(f"推理设备: {device}")
    print(f"Batch size: {args.batch}")

    # 下载 Hugging Face 模型
    print("\n下载 / 加载分类模型...")

    # model_path = hf_hub_download(
    #     repo_id=MODEL_REPO,
    #     filename=MODEL_FILENAME
    # )
    model_path = "/home/chenkejing/PycharmProjects/AI_DatabaseProcess/图像分类模型/白天黑夜分类项目/bdd100k-period-yolov8n-cls_daytime_night_model.pt"
    model = YOLO(model_path)

    print(f"模型类别: {model.names}")

    # 收集图像
    image_paths, invalid_images = collect_images(input_dir)

    if not image_paths:
        print("没有找到有效图像")
        return

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 输出 TSV 格式，便于后续读取
    with output_path.open(
            "w",
            encoding="utf-8",
            newline=""
    ) as f:

        f.write(
            "image_path\tperiod\traw_label\tconfidence\tstatus\n"
        )

        # 先记录无法读取的图像
        for path in invalid_images:
            relative_path = path.relative_to(input_dir)

            f.write(
                f"{relative_path}\tunknown\tunknown\t0.000000\tinvalid_image\n"
            )

        # 分批推理，避免一次性加载大量图像
        for start in tqdm(
                range(0, len(image_paths), args.batch),
                desc="模型预测"
        ):
            batch_paths = image_paths[
                          start:start + args.batch
                          ]

            try:
                results = model.predict(
                    source=[str(p) for p in batch_paths],
                    imgsz=224,
                    batch=args.batch,
                    device=device,
                    verbose=False
                )

                for path, result in zip(batch_paths, results):
                    period, raw_label, confidence = (
                        predict_one_result(result, model)
                    )

                    relative_path = path.relative_to(input_dir)

                    f.write(
                        f"{relative_path}\t"
                        f"{period}\t"
                        f"{raw_label}\t"
                        f"{confidence:.6f}\t"
                        f"ok\n"
                    )

            except Exception as batch_error:
                print(
                    f"\n批次推理失败，尝试逐张预测: {batch_error}"
                )

                # 批次失败时逐张处理，避免单张异常影响整个批次
                for path in batch_paths:
                    relative_path = path.relative_to(input_dir)

                    try:
                        result = model.predict(
                            source=str(path),
                            imgsz=224,
                            device=device,
                            verbose=False
                        )[0]

                        period, raw_label, confidence = (
                            predict_one_result(result, model)
                        )

                        f.write(
                            f"{relative_path}\t"
                            f"{period}\t"
                            f"{raw_label}\t"
                            f"{confidence:.6f}\t"
                            f"ok\n"
                        )

                    except Exception as image_error:
                        print(
                            f"图像预测失败: {path}\n"
                            f"错误: {image_error}"
                        )

                        f.write(
                            f"{relative_path}\t"
                            f"unknown\tunknown\t0.000000\tprediction_error\n"
                        )

    print("\n预测完成")
    print(f"结果保存至: {output_path}")


if __name__ == "__main__":
    main()

"""

python ./图像分类模型/白天黑夜分类项目/1.daytime_night_classify.py \
    --input /data/database/aws_origin_sample/sam3_carpet_train_dataset/date_20261201/images \
    --output /data/database/aws_origin_sample/sam3_carpet_train_dataset/date_20261201/wait_Awaiting_manual_reviewwen_period_predictions.txt \
    --batch 32
    
python 1.daytime_night_classify.py \
    --input /data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered \
    --output /data/database/aws_origin_sample/images/carpet_detection/date_20261201/xanylabel_filtered/wires_filtered_period_predictions.txt \
    --batch 64
    
    
    
    
python ./图像分类模型/白天黑夜分类项目/1.daytime_night_classify.py \
    --input /data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases \
    --output /data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases/wait_Awaiting_manual_reviewwen_period_predictions.txt \
    --batch 32    
    
    
 # 地毯检测
    python ./图像分类模型/白天黑夜分类项目/1.daytime_night_classify.py \
    --input /data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases \
    --output /data/database/aws_origin_sample/images/wire_detection/date_20261216/total_hard_case/carpet_segment/hardcases/wait_Awaiting_manual_reviewwen_period_predictions.txt \
    --batch 32    
    
    
"""

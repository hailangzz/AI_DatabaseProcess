# """
# @File    : database_augment_seg_safe.py
# @Author  : zhangzhuo (modified for YOLOv8-seg, raster-safe cutout)
# @Time    : 2026
# @Description :
#     YOLOv8 Segmentation 数据增强程序
#     - 完全兼容 YOLOv8 官方 segmentation label
#     - polygon 级别增强（非 bbox）
#     - Cutout 安全版本 (raster mask)
# """
# import os
# import random
# from glob import glob
# from pathlib import Path
#
# import cv2
# import numpy as np
# from tqdm import tqdm
#
# import utils.util as util
#
#
# class YOLOSegAugmentor:
#     # def __init__(
#     #     self,
#     #     img_dir,
#     #     label_dir,
#     #     output_dir,
#     #     batch_name,
#     #     augment_sample_number=4000,
#     #     img_size=(1280, 1280),
#     #     long_edge_size=1280,
#     #     flip_prob=0.5,        # 水平翻转概率
#     #     mosaic_prob=0.2,      # Mosaic 概率（当前未使用）
#     #     cutout_prob=0.6,      # Cutout 概率（当前已注释掉）
#     #     hsv_prob=0.1,         # HSV 颜色增强概率
#     #     # hsv_gain=(0.015, 0.3, 0.25),  # HSV 增强幅度 (H, S, V) Saturation（饱和度）:
#     #     #                               # Hue（色相）: H = 0.015 效果：Hue 颜色随机偏移 ±2.7 度 → 颜色轻微变化，不会影响整体色调太多
#     #     #                               # S = 0.7 效果：饱和度随机缩放 0.3~1.7 倍；
#     #     #                               # V = 0.4 效果：亮度整体缩放 0.6~1.4 倍 → 图像变暗或变亮
#     #     hsv_gain=(0.015, 0.3, 0.25),  # 原来是 0.25 → 0.15，整体亮度偏暗
#     #     degrees=180.0,         # 仿射旋转角度范围
#     #     translate=0.1,        # 平移范围占图像比例
#     #     scale=0.1,            # 缩放范围
#     #     shear=2.0,            # 剪切角度范围
#     # ):
#     def __init__(
#             self,
#             img_dir,
#             label_dir,
#             output_dir,
#             batch_name,
#             augment_ratio=2.0,  # ⭐ 改这里
#             img_size=(1280, 1280),
#             long_edge_size=1280,
#             flip_prob=0.2,
#             mosaic_prob=0.2,
#             cutout_prob=0.6,
#             hsv_prob=0.1,
#             # hsv_gain=(0.015, 0.3, 0.25),
#             hsv_gain=(0.015, 0.4, 0.6),  # 推荐的色彩明暗变化
#             degrees=50.0,
#             translate=0.1,
#             scale=0.1,
#             shear=2.0,
#     ):
#         # 初始化路径和参数
#         self.img_dir = img_dir
#         self.label_dir = label_dir
#         self.output_dir = output_dir
#         self.batch_name = batch_name
#
#         # # 获取所有图像文件
#         # self.img_files = sorted(
#         #     glob(os.path.join(img_dir, "*.jpg")) +
#         #     glob(os.path.join(img_dir, "*.jpeg")) +
#         #     glob(os.path.join(img_dir, "*.png"))
#         # )
#
#         # 获取所有图像文件
#         self.img_files = sorted(
#             glob(os.path.join(label_dir, "*.txt"))
#         )
#
#         # 原始数据数量
#         self.num_original = len(self.img_files)
#
#         # ⭐ 倍数参数
#         self.augment_ratio = augment_ratio
#
#         # ⭐ 自动计算增强数量
#         self.augment_sample_number = int(self.num_original * self.augment_ratio)
#
#         print(f"\n========== 数据增强配置 ==========")
#         print(f"原始数据量: {self.num_original}")
#         print(f"增强倍数: {self.augment_ratio}")
#         print(f"生成样本数: {self.augment_sample_number}")
#         print(f"=================================\n")
#
#         self.img_h, self.img_w = img_size
#         self.long_edge_size = long_edge_size
#
#         self.flip_prob = flip_prob
#         self.mosaic_prob = mosaic_prob
#         self.cutout_prob = cutout_prob
#
#         self.hsv_prob = hsv_prob
#         self.h_gain, self.s_gain, self.v_gain = hsv_gain
#
#         self.degrees = degrees
#         self.translate = translate
#         self.scale = scale
#         self.shear = shear
#
#         # 获取所有图像文件
#         # self.img_files = sorted(glob(os.path.join(img_dir, "*.jpg")))
#         self.img_files = sorted(glob(os.path.join(img_dir, "*.jpg")) +
#                                 glob(os.path.join(img_dir, "*.jpeg")) +
#                                 glob(os.path.join(img_dir, "*.png"))
#                                 )
#         # 创建输出文件夹
#         os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)
#         os.makedirs(os.path.join(output_dir, "labels"), exist_ok=True)
#
#         self.save_index = 0  # 用于生成增强图片序号
#
#     # ------------------------------------------------
#     # 读取图像及 YOLOv8 polygon 标签
#     # ------------------------------------------------
#     def load_image_and_labels(self, index):
#         """
#         输入索引，读取图像和对应的 polygon 标签
#         """
#         img_path = self.img_files[index]
#         label_path = os.path.join(
#             self.label_dir, Path(img_path).stem + ".txt"
#         )
#
#         # 读取图像并按最长边缩放
#         img = cv2.imread(img_path)
#         img = util.resize_long_edge_image(img, self.long_edge_size)
#         h, w = img.shape[:2]
#
#         objects = []
#         if os.path.exists(label_path):
#             with open(label_path) as f:
#                 for line in f:
#                     parts = list(map(float, line.strip().split()))
#                     if len(parts) < 7:  # 每个 polygon 至少 3 个点 (6 个值)
#                         continue
#                     cls = int(parts[0])
#                     poly = np.array(parts[1:], dtype=np.float32).reshape(-1, 2)
#                     # YOLO 标签归一化 → 图像坐标
#                     poly[:, 0] *= w
#                     poly[:, 1] *= h
#                     if len(poly) >= 3:
#                         objects.append({"cls": cls, "poly": poly})
#
#         return img, objects
#
#     # ------------------------------------------------
#     # 数据增强函数
#     # ------------------------------------------------
#     def random_brightness_contrast(self, img, brightness=0.1, contrast=0.15):  # brightness 亮度、contrast 对比度
#         # 随机亮度/对比度调整
#         if random.random() > 0.8:
#             return img
#         img = img.astype(np.float32)
#         alpha = 1.0 + random.uniform(-contrast, contrast)
#         beta = random.uniform(-brightness, brightness) * 255
#         img = img * alpha + beta
#         return np.clip(img, 0, 255).astype(np.uint8)
#
#     def add_gaussian_noise(self, img, mean=0, std=20, prob=0.5):
#         # 随机高斯噪声
#         if random.random() > prob:
#             return img
#         noise = np.random.normal(mean, std, img.shape).astype(np.float32)
#         img = img.astype(np.float32) + noise
#         return np.clip(img, 0, 255).astype(np.uint8)
#
#     def random_hsv(self, img):
#         # 随机 HSV 调整
#         if random.random() > self.hsv_prob:
#             return img
#         r = np.random.uniform(-1, 1, 3) * np.array([self.h_gain, self.s_gain, self.v_gain])
#         h, s, v = r
#         img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
#         img[..., 0] = (img[..., 0] + h * 180) % 180
#         img[..., 1] *= (1 + s)
#         img[..., 2] *= (1 + v)
#         img[..., 1:] = np.clip(img[..., 1:], 0, 255)
#         return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_HSV2BGR)
#
#     def random_flip(self, img, objects):
#         # 随机水平翻转
#         if random.random() < self.flip_prob:
#             img = np.fliplr(img).copy()
#             w = img.shape[1]
#             for obj in objects:
#                 obj["poly"][:, 0] = w - obj["poly"][:, 0]
#         return img, objects
#
#     # ------------------------------------------------
#     # Cutout + polygon mask 安全版本
#     # ------------------------------------------------
#     def cutout_with_mask_raster_safe(
#             self, img, objects,
#             max_h_ratio=0.4, max_w_ratio=0.4,
#             num_holes=(1, 3),
#             max_try=50
#     ):
#         h, w = img.shape[:2]
#         num_holes = random.randint(*num_holes)
#
#         # 1️⃣ 创建所有 polygon 的 union mask，用于判断 cutout 是否完全被包围
#         union_mask = np.zeros((h, w), dtype=np.uint8)
#         for obj in objects:
#             pts = obj["poly"].astype(np.int32)
#             cv2.fillPoly(union_mask, [pts], 255)
#
#         cutouts = []
#
#         # 2️⃣ 随机生成 cutout 区域
#         for _ in range(num_holes):
#             for _try in range(max_try):
#                 ch = random.randint(int(0.05 * h), int(max_h_ratio * h))
#                 cw = random.randint(int(0.05 * w), int(max_w_ratio * w))
#                 x = random.randint(0, w - cw)
#                 y = random.randint(0, h - ch)
#
#                 roi = union_mask[y:y + ch, x:x + cw]
#
#                 # 如果 cutout 完全在 polygon 内 → 放弃，保证不会被完全包围
#                 if np.all(roi == 255):
#                     continue
#
#                 # 相交或相离均可接受
#                 cutouts.append((x, y, cw, ch))
#                 # 图像 cutout
#                 img[y:y + ch, x:x + cw] = np.random.randint(0, 255, (ch, cw, 3), dtype=np.uint8)
#                 break
#
#         new_objects = []
#
#         # 3️⃣ 对每个 object，生成 mask 并在 mask 上挖洞
#         for obj in objects:
#             obj_mask = np.zeros((h, w), dtype=np.uint8)
#             pts = obj["poly"].astype(np.int32)
#             cv2.fillPoly(obj_mask, [pts], 255)
#
#             # 挖洞，确保 cutout 区域在 polygon 中不被标注
#             for x, y, cw, ch in cutouts:
#                 obj_mask[y:y + ch, x:x + cw] = 0
#
#             # 4️⃣ mask → polygon，提取外轮廓（忽略 hole）
#             contours, hierarchy = cv2.findContours(
#                 obj_mask,
#                 cv2.RETR_CCOMP,
#                 cv2.CHAIN_APPROX_SIMPLE
#             )
#
#             if hierarchy is None:
#                 continue
#
#             for i, cnt in enumerate(contours):
#                 # 只保留外轮廓（非 hole）
#                 if hierarchy[0][i][3] != -1:
#                     continue
#                 if len(cnt) >= 3:
#                     new_objects.append({
#                         "cls": obj["cls"],
#                         "poly": cnt.reshape(-1, 2)
#                     })
#
#         return img, new_objects
#
#     def random_rotate(self, img, objects):
#         """
#         随机旋转（polygon 同步变换）
#         - 保持目标尽量不裁剪
#         - 自动过滤越界 polygon
#         """
#         if random.random() > 0.35:  # ⭐ 控制旋转概率（建议不要太高）
#             return img, objects
#
#         h, w = img.shape[:2]
#
#         # 随机角度（建议小角度更真实）
#         angle = random.uniform(-self.degrees, self.degrees)
#
#         # 旋转中心
#         cx, cy = w / 2, h / 2
#
#         # 仿射矩阵
#         M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
#
#         # 计算新图尺寸（防止裁剪）
#         cos = abs(M[0, 0])
#         sin = abs(M[0, 1])
#         new_w = int((h * sin) + (w * cos))
#         new_h = int((h * cos) + (w * sin))
#
#         # 平移补偿
#         M[0, 2] += (new_w / 2) - cx
#         M[1, 2] += (new_h / 2) - cy
#
#         # 图像旋转
#         rotated_img = cv2.warpAffine(
#             img,
#             M,
#             (new_w, new_h),
#             flags=cv2.INTER_LINEAR,
#             borderValue=(114, 114, 114)
#         )
#
#         new_objects = []
#
#         # polygon 同步旋转
#         for obj in objects:
#             poly = obj["poly"]
#
#             # 转齐次坐标
#             ones = np.ones((poly.shape[0], 1))
#             pts = np.hstack([poly, ones])
#
#             # 仿射变换
#             rotated_pts = pts @ M.T
#
#             # 过滤掉完全出界的 polygon
#             if (
#                     rotated_pts[:, 0].max() < 0 or
#                     rotated_pts[:, 1].max() < 0 or
#                     rotated_pts[:, 0].min() > new_w or
#                     rotated_pts[:, 1].min() > new_h
#             ):
#                 continue
#
#             new_objects.append({
#                 "cls": obj["cls"],
#                 "poly": rotated_pts
#             })
#
#         return rotated_img, new_objects
#
#     # ------------------------------------------------
#     # 保存增强图像及 YOLOv8 segmentation 标签
#     # ------------------------------------------------
#     def save_sample(self, img, objects):
#         h, w = img.shape[:2]
#         img_name = f"augment_{self.batch_name}_{self.save_index:06d}.jpg"
#         label_name = img_name.replace(".jpg", ".txt")
#         # 保存增强后的图像
#         cv2.imwrite(os.path.join(self.output_dir, "images", img_name), img)
#
#         # 保存 polygon 标签（带洞）
#         with open(os.path.join(self.output_dir, "labels", label_name), "w") as f:
#             for obj in objects:
#                 poly = obj["poly"].astype(np.float32)
#                 # 转为归一化坐标
#                 poly[:, 0] /= w
#                 poly[:, 1] /= h
#                 poly = np.clip(poly, 0, 1).reshape(-1)
#                 if len(poly) < 6:
#                     continue
#                 line = " ".join([str(obj["cls"])] + [f"{v:.6f}" for v in poly])
#                 f.write(line + "\n")
#
#         self.save_index += 1
#
#     # ------------------------------------------------
#     # 数据增强 pipeline
#     # ------------------------------------------------
#     def apply_pipeline(self):
#         idx = random.randint(0, len(self.img_files) - 1)
#         img, objects = self.load_image_and_labels(idx)
#
#         # ⭐ 先做几何变换（最重要）
#         img, objects = self.random_rotate(img, objects)
#
#         # 颜色类增强
#         img = self.random_hsv(img)
#         img = self.random_brightness_contrast(img)
#         img = self.add_gaussian_noise(img, mean=0, std=10, prob=0.5)
#
#         # 空间增强
#         img, objects = self.random_flip(img, objects)
#
#         # ⭐ 最后做 cutout（避免影响旋转）
#         img, objects = self.cutout_with_mask_raster_safe(img, objects)
#
#         self.save_sample(img, objects)
#         return img, objects
#
#
# # ------------------------------------------------
# # 主函数
# # ------------------------------------------------
# if __name__ == "__main__":
#     augmentor = YOLOSegAugmentor(
#         img_dir="/data/robot_data/period_sampled/wire_detection/date_20261203/day",
#         label_dir="/data/robot_data/period_sampled/wire_detection/date_20261203/yolov8_labels/seg",
#         output_dir="/data/robot_data/period_sampled/wire_detection/date_20261203/segment_database_augmentor_20261204_batch1",
#         batch_name="segment_real_wire_seg_20261204_batch1",
#         # augment_ratio=3.0  # 高价值样本
#         augment_ratio=1.0  # 低价值样本
#     )
#
#     total = augmentor.augment_sample_number
#     with tqdm(total=total, desc="YOLOv8-Seg Augmenting", unit="img", ncols=100, dynamic_ncols=True) as pbar:
#         for i in range(total):
#             augmentor.apply_pipeline()
#             pbar.set_postfix({"saved": augmentor.save_index})
#             pbar.update(1)
#
# '''
# 建议数据增强数量为2~3倍
# '''


"""
@File    : database_augment_seg_safe.py
@Author  : zhangzhuo
@Time    : 2026
@Description :
    YOLOv8 Segmentation 数据增强程序

    功能：
    1. 完全兼容 YOLOv8 官方 segmentation polygon 标签
    2. 随机旋转，角度限制在 ±30°
    3. 旋转后自动缩放，保证最长边不超过 1024
    4. 随机水平翻转
    5. HSV 颜色增强
    6. 随机亮度、对比度增强
    7. 高斯噪声增强
    8. 随机不规则多边形 Cutout
    9. Cutout 同步更新 segmentation mask
    10. 自动过滤过小的 polygon 碎片

    注意：
    YOLOv8 segmentation 标签不支持真正的内部孔洞，
    因此 Cutout 尽量避免在目标内部制造封闭孔洞。
"""

import os
import random
from glob import glob
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


class YOLOSegAugmentor:

    def __init__(
            self,
            img_dir,
            label_dir,
            output_dir,
            batch_name,

            augment_ratio=2.0,

            img_size=(1024, 1024),
            long_edge_size=1024,

            flip_prob=0.2,
            mosaic_prob=0.2,  # 当前未实现 Mosaic，保留参数兼容原配置
            cutout_prob=0.6,

            hsv_prob=0.1,
            hsv_gain=(0.015, 0.4, 0.6),

            degrees=30.0,
            rotate_prob=0.35,

            translate=0.1,
            scale=0.1,
            shear=2.0,

    ):

        # -----------------------------------------
        # 基础路径
        # -----------------------------------------

        self.img_dir = img_dir
        self.label_dir = label_dir
        self.output_dir = output_dir
        self.batch_name = batch_name

        # -----------------------------------------
        # 获取图像文件
        # -----------------------------------------

        self.img_files = sorted(
            glob(os.path.join(img_dir, "*.jpg")) +
            glob(os.path.join(img_dir, "*.jpeg")) +
            glob(os.path.join(img_dir, "*.png")) +
            glob(os.path.join(img_dir, "*.JPG")) +
            glob(os.path.join(img_dir, "*.JPEG")) +
            glob(os.path.join(img_dir, "*.PNG"))
        )

        # 只保留具有对应 TXT 标签的图像
        self.img_files = [
            p for p in self.img_files
            if os.path.isfile(
                os.path.join(
                    label_dir,
                    Path(p).stem + ".txt"
                )
            )
        ]

        self.num_original = len(self.img_files)

        if self.num_original == 0:
            raise ValueError(
                f"没有找到有效的图像及对应标签！\n"
                f"图像目录: {img_dir}\n"
                f"标签目录: {label_dir}"
            )

        # -----------------------------------------
        # 增强数量
        # -----------------------------------------

        self.augment_ratio = augment_ratio

        self.augment_sample_number = int(
            self.num_original * self.augment_ratio
        )

        # -----------------------------------------
        # 图像尺寸
        # -----------------------------------------

        self.img_h, self.img_w = img_size

        self.long_edge_size = long_edge_size

        # -----------------------------------------
        # 增强参数
        # -----------------------------------------

        self.flip_prob = flip_prob
        self.mosaic_prob = mosaic_prob
        self.cutout_prob = cutout_prob

        self.hsv_prob = hsv_prob
        self.h_gain, self.s_gain, self.v_gain = hsv_gain

        self.degrees = min(abs(degrees), 30.0)
        self.rotate_prob = rotate_prob

        self.translate = translate
        self.scale = scale
        self.shear = shear

        # -----------------------------------------
        # Cutout 参数
        # -----------------------------------------

        self.cutout_max_h_ratio = 0.3
        self.cutout_max_w_ratio = 0.3

        self.cutout_num_holes = (1, 3)

        # 最小 polygon 碎片面积
        self.min_polygon_area = 3.0

        # -----------------------------------------
        # 输出目录
        # -----------------------------------------

        self.image_output_dir = os.path.join(
            output_dir,
            "images"
        )

        self.label_output_dir = os.path.join(
            output_dir,
            "labels"
        )

        os.makedirs(
            self.image_output_dir,
            exist_ok=True
        )

        os.makedirs(
            self.label_output_dir,
            exist_ok=True
        )

        self.save_index = 0

        # -----------------------------------------
        # 打印配置
        # -----------------------------------------

        print("\n========== YOLOv8-Seg 数据增强配置 ==========")

        print(f"图像目录: {self.img_dir}")
        print(f"标签目录: {self.label_dir}")

        print(f"原始有效样本数量: {self.num_original}")

        print(f"增强倍数: {self.augment_ratio}")

        print(
            f"计划生成增强样本: "
            f"{self.augment_sample_number}"
        )

        print(f"最大旋转角度: ±{self.degrees}°")

        print(f"旋转概率: {self.rotate_prob}")

        print(
            f"最大图像边长: "
            f"{self.long_edge_size}px"
        )

        print(f"水平翻转概率: {self.flip_prob}")

        print(f"HSV增强概率: {self.hsv_prob}")

        print(f"Cutout概率: {self.cutout_prob}")

        print(
            f"Cutout最大尺寸: "
            f"{self.cutout_max_w_ratio * 100:.0f}% × "
            f"{self.cutout_max_h_ratio * 100:.0f}%"
        )

        print("Cutout形状: 随机不规则多边形")

        print("============================================\n")

    # =================================================
    # 图像最长边缩放
    # =================================================

    def resize_long_edge(self, img, objects=None):
        """
        按最长边缩放图像。

        同步缩放 polygon 坐标。
        不改变图像宽高比例。
        """

        h, w = img.shape[:2]

        max_edge = self.long_edge_size

        if max(h, w) <= max_edge:
            return img, objects

        ratio = max_edge / max(h, w)

        new_w = max(1, int(round(w * ratio)))
        new_h = max(1, int(round(h * ratio)))

        img = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA
        )

        if objects is not None:

            for obj in objects:
                obj["poly"][:, 0] *= ratio
                obj["poly"][:, 1] *= ratio

        return img, objects

    # =================================================
    # 读取图像及 YOLOv8 polygon 标签
    # =================================================

    def load_image_and_labels(self, index):

        img_path = self.img_files[index]

        label_path = os.path.join(
            self.label_dir,
            Path(img_path).stem + ".txt"
        )

        img = cv2.imread(img_path)

        if img is None:
            raise RuntimeError(
                f"图像读取失败: {img_path}"
            )

        # 图像首先缩放到最长边不超过1024
        img, _ = self.resize_long_edge(img)

        h, w = img.shape[:2]

        objects = []

        if os.path.exists(label_path):

            with open(
                    label_path,
                    "r",
                    encoding="utf-8"
            ) as f:

                for line in f:

                    line = line.strip()

                    if not line:
                        continue

                    try:
                        parts = list(
                            map(float, line.split())
                        )
                    except ValueError:
                        continue

                    # 至少3个点
                    if len(parts) < 7:
                        continue

                    # class + 偶数个坐标
                    if (len(parts) - 1) % 2 != 0:
                        continue

                    cls = int(parts[0])

                    poly = np.array(
                        parts[1:],
                        dtype=np.float32
                    ).reshape(-1, 2)

                    if not np.all(np.isfinite(poly)):
                        continue

                    # YOLO归一化坐标转图像坐标
                    poly[:, 0] *= w
                    poly[:, 1] *= h

                    poly[:, 0] = np.clip(
                        poly[:, 0], 0, w - 1
                    )

                    poly[:, 1] = np.clip(
                        poly[:, 1], 0, h - 1
                    )

                    if len(poly) < 3:
                        continue

                    objects.append({
                        "cls": cls,
                        "poly": poly
                    })

        return img, objects

    # =================================================
    # 随机亮度与对比度
    # =================================================

    def random_brightness_contrast(
            self,
            img,
            brightness=0.1,
            contrast=0.15
    ):

        if random.random() > 0.8:
            return img

        img = img.astype(np.float32)

        alpha = 1.0 + random.uniform(
            -contrast,
            contrast
        )

        beta = random.uniform(
            -brightness,
            brightness
        ) * 255

        img = img * alpha + beta

        return np.clip(
            img,
            0,
            255
        ).astype(np.uint8)

    # =================================================
    # 高斯噪声
    # =================================================

    def add_gaussian_noise(
            self,
            img,
            mean=0,
            std=10,
            prob=0.5
    ):

        if random.random() > prob:
            return img

        noise = np.random.normal(
            mean,
            std,
            img.shape
        ).astype(np.float32)

        img = img.astype(np.float32) + noise

        return np.clip(
            img,
            0,
            255
        ).astype(np.uint8)

    # =================================================
    # HSV颜色增强
    # =================================================

    def random_hsv(self, img):

        if random.random() > self.hsv_prob:
            return img

        r = np.random.uniform(
            -1,
            1,
            3
        ) * np.array([
            self.h_gain,
            self.s_gain,
            self.v_gain
        ])

        h, s, v = r

        hsv = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2HSV
        ).astype(np.float32)

        hsv[..., 0] = (
                              hsv[..., 0] + h * 180
                      ) % 180

        hsv[..., 1] *= (1 + s)

        hsv[..., 2] *= (1 + v)

        hsv[..., 1:] = np.clip(
            hsv[..., 1:],
            0,
            255
        )

        return cv2.cvtColor(
            hsv.astype(np.uint8),
            cv2.COLOR_HSV2BGR
        )

    # =================================================
    # 随机水平翻转
    # =================================================

    def random_flip(self, img, objects):

        if random.random() < self.flip_prob:

            img = np.fliplr(img).copy()

            w = img.shape[1]

            for obj in objects:
                obj["poly"][:, 0] = (
                        w - 1 - obj["poly"][:, 0]
                )

        return img, objects

    # =================================================
    # 随机旋转
    # =================================================

    def random_rotate(self, img, objects):
        """
        随机旋转。

        1. 最大旋转角度 ±30°
        2. 扩展画布，避免旋转裁剪
        3. polygon 同步旋转
        4. 旋转后自动缩放到最长边1024以内
        """

        if random.random() > self.rotate_prob:
            return img, objects

        h, w = img.shape[:2]

        angle = random.uniform(
            -self.degrees,
            self.degrees
        )

        cx = w / 2
        cy = h / 2

        M = cv2.getRotationMatrix2D(
            (cx, cy),
            angle,
            1.0
        )

        # 计算旋转后画布尺寸
        cos = abs(M[0, 0])
        sin = abs(M[0, 1])

        new_w = int(
            h * sin + w * cos
        )

        new_h = int(
            h * cos + w * sin
        )

        # 平移补偿
        M[0, 2] += new_w / 2 - cx
        M[1, 2] += new_h / 2 - cy

        # 旋转图像
        rotated_img = cv2.warpAffine(
            img,
            M,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(114, 114, 114)
        )

        new_objects = []

        # polygon同步旋转
        for obj in objects:

            poly = obj["poly"].astype(
                np.float32
            )

            ones = np.ones(
                (poly.shape[0], 1),
                dtype=np.float32
            )

            pts = np.hstack([
                poly,
                ones
            ])

            rotated_pts = pts @ M.T

            # 过滤无效polygon
            if not np.all(
                    np.isfinite(rotated_pts)
            ):
                continue

            if len(rotated_pts) < 3:
                continue

            new_objects.append({
                "cls": obj["cls"],
                "poly": rotated_pts
            })

        # 旋转后缩放
        rotated_img, new_objects = (
            self.resize_long_edge(
                rotated_img,
                new_objects
            )
        )

        return rotated_img, new_objects

    # =================================================
    # 生成随机不规则多边形 Cutout
    # =================================================

    def generate_random_polygon_mask(
            self,
            h,
            w,
            max_h_ratio=0.3,
            max_w_ratio=0.3
    ):
        """
        生成随机不规则多边形mask。

        通过随机角度和随机半径构造不规则轮廓。
        """

        # 随机遮挡尺寸
        max_ch = max(
            2,
            int(h * max_h_ratio)
        )

        max_cw = max(
            2,
            int(w * max_w_ratio)
        )

        min_ch = min(
            max_ch,
            max(2, int(h * 0.05))
        )

        min_cw = min(
            max_cw,
            max(2, int(w * 0.05))
        )

        ch = random.randint(
            min_ch,
            max_ch
        )

        cw = random.randint(
            min_cw,
            max_cw
        )

        # 随机中心
        cx = random.randint(
            0,
            w - 1
        )

        cy = random.randint(
            0,
            h - 1
        )

        # 随机顶点数
        num_points = random.randint(
            6,
            12
        )

        # 随机角度并排序
        angles = np.sort(
            np.random.uniform(
                0,
                2 * np.pi,
                num_points
            )
        )

        points = []

        for angle in angles:
            # 随机半径
            rx = random.uniform(
                0.2 * cw,
                0.5 * cw
            )

            ry = random.uniform(
                0.2 * ch,
                0.5 * ch
            )

            px = int(
                cx + rx * np.cos(angle)
            )

            py = int(
                cy + ry * np.sin(angle)
            )

            px = np.clip(
                px,
                0,
                w - 1
            )

            py = np.clip(
                py,
                0,
                h - 1
            )

            points.append([
                px,
                py
            ])

        points = np.array(
            points,
            dtype=np.int32
        )

        mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        cv2.fillPoly(
            mask,
            [points],
            255
        )

        return mask

    # =================================================
    # Cutout 不规则多边形安全增强
    # =================================================

    def cutout_with_mask_raster_safe(
            self,
            img,
            objects,
            max_h_ratio=0.3,
            max_w_ratio=0.3,
            num_holes=(1, 3),
            max_try=50
    ):
        """
        随机不规则多边形 Cutout。

        1. 随机生成不规则遮挡区域
        2. 避免遮挡区域完全位于单个目标内部
        3. 图像区域使用随机噪声填充
        4. 同步修改目标mask
        5. 提取新的外轮廓
        6. 过滤过小碎片

        注意：
        YOLO polygon 不支持内部孔洞。
        """

        h, w = img.shape[:2]

        if h < 2 or w < 2:
            return img, objects

        num_holes = random.randint(
            *num_holes
        )

        # -----------------------------------------
        # 创建每个目标的mask
        # -----------------------------------------

        object_masks = []

        for obj in objects:
            obj_mask = np.zeros(
                (h, w),
                dtype=np.uint8
            )

            pts = np.round(
                obj["poly"]
            ).astype(np.int32)

            cv2.fillPoly(
                obj_mask,
                [pts],
                255
            )

            object_masks.append(
                obj_mask
            )

        # -----------------------------------------
        # 生成遮挡区域
        # -----------------------------------------

        cutout_masks = []

        for _ in range(num_holes):

            for _try in range(max_try):

                cutout_mask = (
                    self.generate_random_polygon_mask(
                        h,
                        w,
                        max_h_ratio,
                        max_w_ratio
                    )
                )

                cutout_area = np.count_nonzero(
                    cutout_mask
                )

                if cutout_area == 0:
                    continue

                # ---------------------------------
                # 判断是否完全位于某个目标内部
                # ---------------------------------

                fully_inside_object = False

                for obj_mask in object_masks:

                    overlap = cv2.bitwise_and(
                        cutout_mask,
                        obj_mask
                    )

                    overlap_area = np.count_nonzero(
                        overlap
                    )

                    if overlap_area == cutout_area:
                        fully_inside_object = True
                        break

                if fully_inside_object:
                    continue

                cutout_masks.append(
                    cutout_mask
                )

                break

        # -----------------------------------------
        # 合并所有遮挡区域
        # -----------------------------------------

        combined_cutout_mask = np.zeros(
            (h, w),
            dtype=np.uint8
        )

        for cutout_mask in cutout_masks:
            combined_cutout_mask = (
                cv2.bitwise_or(
                    combined_cutout_mask,
                    cutout_mask
                )
            )

        # -----------------------------------------
        # 图像应用随机噪声遮挡
        # -----------------------------------------

        if np.any(combined_cutout_mask):
            noise = np.random.randint(
                0,
                256,
                img.shape,
                dtype=np.uint8
            )

            img[
                combined_cutout_mask > 0
                ] = noise[
                combined_cutout_mask > 0
                ]

        # -----------------------------------------
        # 同步修改 segmentation mask
        # -----------------------------------------

        new_objects = []

        for obj in objects:

            obj_mask = np.zeros(
                (h, w),
                dtype=np.uint8
            )

            pts = np.round(
                obj["poly"]
            ).astype(np.int32)

            cv2.fillPoly(
                obj_mask,
                [pts],
                255
            )

            # 移除Cutout遮挡区域
            obj_mask[
                combined_cutout_mask > 0
                ] = 0

            # 提取外轮廓
            contours, hierarchy = (
                cv2.findContours(
                    obj_mask,
                    cv2.RETR_CCOMP,
                    cv2.CHAIN_APPROX_SIMPLE
                )
            )

            if hierarchy is None:
                continue

            # 每个外轮廓作为一个独立实例polygon
            for i, cnt in enumerate(contours):

                # 只保留外轮廓
                if hierarchy[0][i][3] != -1:
                    continue

                if len(cnt) < 3:
                    continue

                area = cv2.contourArea(cnt)

                # 过滤极小碎片
                if area < self.min_polygon_area:
                    continue

                poly = cnt.reshape(
                    -1,
                    2
                ).astype(np.float32)

                new_objects.append({
                    "cls": obj["cls"],
                    "poly": poly
                })

        return img, new_objects

    # =================================================
    # 保存增强图像及 YOLOv8 segmentation 标签
    # =================================================

    def save_sample(self, img, objects):

        h, w = img.shape[:2]

        img_name = (
            f"augment_{self.batch_name}_"
            f"{self.save_index:06d}.jpg"
        )

        label_name = img_name.replace(
            ".jpg",
            ".txt"
        )

        img_path = os.path.join(
            self.image_output_dir,
            img_name
        )

        label_path = os.path.join(
            self.label_output_dir,
            label_name
        )

        # -----------------------------------------
        # 保存图像
        # -----------------------------------------

        success = cv2.imwrite(
            img_path,
            img,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                95
            ]
        )

        if not success:
            raise RuntimeError(
                f"图像保存失败: {img_path}"
            )

        # -----------------------------------------
        # 保存 YOLO polygon 标签
        # -----------------------------------------

        with open(
                label_path,
                "w",
                encoding="utf-8"
        ) as f:

            for obj in objects:

                poly = obj["poly"].astype(
                    np.float32
                ).copy()

                if len(poly) < 3:
                    continue

                # 归一化坐标
                poly[:, 0] /= w
                poly[:, 1] /= h

                poly = np.clip(
                    poly,
                    0,
                    1
                )

                poly = poly.reshape(-1)

                if len(poly) < 6:
                    continue

                line = " ".join(
                    [str(obj["cls"])] +
                    [
                        f"{v:.6f}"
                        for v in poly
                    ]
                )

                f.write(
                    line + "\n"
                )

        self.save_index += 1

    # =================================================
    # 数据增强 Pipeline
    # =================================================

    def apply_pipeline(self):

        # 随机选择一张原始图像
        idx = random.randint(
            0,
            len(self.img_files) - 1
        )

        img, objects = (
            self.load_image_and_labels(idx)
        )

        # -----------------------------------------
        # 1. 几何变换：随机旋转
        # -----------------------------------------

        img, objects = self.random_rotate(
            img,
            objects
        )

        # -----------------------------------------
        # 2. HSV颜色增强
        # -----------------------------------------

        img = self.random_hsv(img)

        # -----------------------------------------
        # 3. 亮度与对比度增强
        # -----------------------------------------

        img = self.random_brightness_contrast(
            img
        )

        # -----------------------------------------
        # 4. 高斯噪声
        # -----------------------------------------

        img = self.add_gaussian_noise(
            img,
            mean=0,
            std=10,
            prob=0.5
        )

        # -----------------------------------------
        # 5. 随机水平翻转
        # -----------------------------------------

        img, objects = self.random_flip(
            img,
            objects
        )

        # -----------------------------------------
        # 6. 随机不规则多边形 Cutout
        # -----------------------------------------

        if random.random() < self.cutout_prob:
            img, objects = (
                self.cutout_with_mask_raster_safe(
                    img,
                    objects,
                    max_h_ratio=self.cutout_max_h_ratio,
                    max_w_ratio=self.cutout_max_w_ratio,
                    num_holes=self.cutout_num_holes
                )
            )

        # -----------------------------------------
        # 7. 最终尺寸检查
        # -----------------------------------------

        img, objects = self.resize_long_edge(
            img,
            objects
        )

        # -----------------------------------------
        # 8. 保存
        # -----------------------------------------

        self.save_sample(
            img,
            objects
        )

        return img, objects


# =====================================================
# 主函数
# =====================================================

if __name__ == "__main__":

    augmentor = YOLOSegAugmentor(

        # -----------------------------------------
        # 输入路径
        # -----------------------------------------

        img_dir=(
            "/data/database/aws_origin_sample/images/wire_detection/date_20261204/total_hard_case/wire_segment/merged_sample_dataset"
        ),

        label_dir=(
            "/data/database/aws_origin_sample/images/wire_detection/date_20261204/total_hard_case/wire_segment/yolov8_labels/seg"
        ),

        # -----------------------------------------
        # 输出路径
        # -----------------------------------------

        output_dir=(
            "/data/database/aws_origin_sample/images/wire_detection/date_20261204/total_hard_case/wire_segment/"
            "segment_database_augmentor_20261216_batch2"
        ),

        batch_name="segment_real_wire_seg_20261216_batch2",

        # -----------------------------------------
        # 增强数量
        # -----------------------------------------

        augment_ratio=1.0,

        # -----------------------------------------
        # 图像尺寸
        # -----------------------------------------

        img_size=(1024, 1024),

        long_edge_size=1024,

        # -----------------------------------------
        # 几何增强
        # -----------------------------------------

        flip_prob=0.2,

        degrees=30.0,

        rotate_prob=0.35,

        # -----------------------------------------
        # 颜色增强
        # -----------------------------------------

        hsv_prob=0.1,

        hsv_gain=(0.015, 0.4, 0.6),

        # -----------------------------------------
        # Cutout
        # -----------------------------------------

        cutout_prob=0.6,

    )

    # ---------------------------------------------
    # 开始增强
    # ---------------------------------------------

    total = augmentor.augment_sample_number

    with tqdm(
            total=total,
            desc="YOLOv8-Seg Augmenting",
            unit="img",
            ncols=100,
            dynamic_ncols=True
    ) as pbar:

        for i in range(total):
            augmentor.apply_pipeline()

            pbar.set_postfix({
                "saved": augmentor.save_index
            })

            pbar.update(1)

    print("\n========== 数据增强完成 ==========")

    print(
        f"原始图像数量: {augmentor.num_original}"
    )

    print(
        f"生成增强图像数量: {augmentor.save_index}"
    )

    print(
        f"输出图像目录: {augmentor.image_output_dir}"
    )

    print(
        f"输出标签目录: {augmentor.label_output_dir}"
    )

    print("==================================")

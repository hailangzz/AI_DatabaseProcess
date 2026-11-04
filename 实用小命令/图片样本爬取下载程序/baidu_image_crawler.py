# !/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
百度图片批量下载工具

功能：
1. 根据关键词搜索百度图片
2. 指定图片保存目录
3. 指定目标下载数量
4. 图片格式校验，过滤无法解码的图片
5. 基于 SHA256 对图片内容去重
6. 自动重试，跳过失效链接
7. 控制请求频率

注意：
百度接口可能变化，部分链接可能因防盗链或访问限制而失效。
请遵守网站使用规则和图片版权要求。
"""

import argparse
import hashlib
import io
import json
import logging
import time
from pathlib import Path

import requests
from PIL import Image, UnidentifiedImageError

API_URL = "https://image.baidu.com/search/acjson"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/130.0.0.0 Safari/537.36"
    ),
    "Referer": "https://image.baidu.com/",
}

IMAGE_FIELDS = ("objURL", "middleURL", "hoverURL", "thumbURL")

SUPPORTED_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "GIF": ".gif",
    "BMP": ".bmp",
    "TIFF": ".tiff",
}


def create_session():
    """创建 HTTP 会话。"""
    session = requests.Session()
    session.headers.update(HEADERS)
    return session


def search_images(session, keyword, page, page_size=30):
    """获取一页百度图片搜索结果。"""
    params = {
        "tn": "resultjson_com",
        "ipn": "rj",
        "ct": "201326592",
        "fp": "result",
        "word": keyword,
        "queryWord": keyword,
        "ie": "utf-8",
        "oe": "utf-8",
        "pn": page * page_size,
        "rn": page_size,
        "gsm": "1e",
    }

    try:
        response = session.get(
            API_URL,
            params=params,
            timeout=(5, 15),
        )
        response.raise_for_status()
        response.encoding = "utf-8"

        # 百度接口一般返回 JSON；部分响应可能带有额外文本。
        text = response.text.strip()
        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end < start:
            logging.warning("搜索结果不是有效 JSON")
            return []

        data = json.loads(text[start:end + 1])
        results = data.get("data", [])

        return [
            item for item in results
            if isinstance(item, dict) and item.get("isError") != "1"
        ]

    except (requests.RequestException, ValueError) as exc:
        logging.warning("搜索第 %s 页失败：%s", page + 1, exc)
        return []


def extract_urls(item):
    """按优先级提取候选图片链接。"""
    urls = []

    for field in IMAGE_FIELDS:
        value = item.get(field)

        if isinstance(value, str) and value.startswith("http"):
            if value not in urls:
                urls.append(value)

    return urls


def download_image(session, url):
    """下载并校验图片，返回图片字节、格式及 SHA256。"""
    try:
        response = session.get(
            url,
            timeout=(5, 20),
            stream=True,
        )
        response.raise_for_status()

        # 避免下载异常的大文件。
        max_bytes = 25 * 1024 * 1024
        buffer = bytearray()

        for chunk in response.iter_content(chunk_size=65536):
            if not chunk:
                continue

            buffer.extend(chunk)

            if len(buffer) > max_bytes:
                return None

        raw = bytes(buffer)

        if not raw:
            return None

        # 验证文件确实是可解码的图片。
        with Image.open(io.BytesIO(raw)) as img:
            img.verify()
            image_format = img.format

        extension = SUPPORTED_EXTENSIONS.get(image_format)

        if extension is None:
            return None

        digest = hashlib.sha256(raw).hexdigest()

        return raw, extension, digest

    except (
            requests.RequestException,
            UnidentifiedImageError,
            OSError,
            ValueError,
    ):
        return None


def crawl(keyword, save_dir, target_count, delay=0.5):
    """搜索并下载图片。"""
    save_dir = Path(save_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)

    session = create_session()

    # 支持断点续跑：已有图片计入数量，并参与去重。
    existing_hashes = set()
    existing_count = 0

    for path in save_dir.iterdir():
        if not path.is_file():
            continue

        try:
            raw = path.read_bytes()
            with Image.open(io.BytesIO(raw)) as img:
                img.verify()

            existing_hashes.add(hashlib.sha256(raw).hexdigest())
            existing_count += 1
        except (OSError, UnidentifiedImageError):
            continue

    downloaded = existing_count
    attempted_urls = set()
    page = 0
    max_pages = max(20, target_count * 3)

    logging.info("关键词：%s", keyword)
    logging.info("保存目录：%s", save_dir)
    logging.info("目标数量：%s", target_count)
    logging.info("目录中已有有效图片：%s", existing_count)

    try:
        while downloaded < target_count and page < max_pages:
            results = search_images(session, keyword, page)

            if not results:
                logging.info("第 %s 页没有获取到结果", page + 1)
                page += 1
                time.sleep(max(delay, 1.0))
                continue

            new_url_count = 0

            for item in results:
                if downloaded >= target_count:
                    break

                for url in extract_urls(item):
                    if url in attempted_urls:
                        continue

                    attempted_urls.add(url)
                    new_url_count += 1

                    result = download_image(session, url)

                    if result is None:
                        continue

                    raw, extension, digest = result

                    # 内容去重。
                    if digest in existing_hashes:
                        continue

                    filename = (
                        f"{keyword}_{downloaded + 1:05d}_{digest[:8]}"
                        f"{extension}"
                    )
                    save_path = save_dir / filename

                    try:
                        save_path.write_bytes(raw)
                    except OSError as exc:
                        logging.warning("保存失败：%s", exc)
                        continue

                    existing_hashes.add(digest)
                    downloaded += 1

                    logging.info(
                        "[%s/%s] 已保存：%s",
                        downloaded,
                        target_count,
                        filename,
                    )

                    # 每次成功下载后稍作停顿。
                    time.sleep(delay)

                    if downloaded >= target_count:
                        break

            logging.info(
                "第 %s 页处理结束，本页候选链接数：%s，当前图片数：%s",
                page + 1,
                new_url_count,
                downloaded,
            )

            page += 1

            if downloaded < target_count:
                time.sleep(max(delay, 0.5))

    except KeyboardInterrupt:
        logging.warning("用户中断，已下载的图片会保留在本地")

    finally:
        session.close()

    logging.info(
        "任务结束：目录中有效图片共 %s 张，目标为 %s 张",
        downloaded,
        target_count,
    )


def main():
    parser = argparse.ArgumentParser(
        description="百度图片搜索与批量下载工具"
    )

    parser.add_argument(
        "--keyword",
        required=True,
        help="搜索关键词，例如：地面电线",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="图片保存目录，例如：/data/datasets/wire",
    )

    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="目标图片数量，默认 100",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0.5,
        help="请求间隔秒数，默认 0.5，建议适当调大",
    )

    args = parser.parse_args()

    if args.count <= 0:
        parser.error("--count 必须大于 0")

    if args.delay < 0:
        parser.error("--delay 不能小于 0")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    crawl(
        keyword=args.keyword,
        save_dir=args.output,
        target_count=args.count,
        delay=args.delay,
    )


if __name__ == "__main__":
    main()

"""

python baidu_image_crawler.py \
    --keyword "伸缩隔离警示柱" \
    --output "/data/database/standbaseDetection/baidu_standbase_images" \
    --count 2000
    
    
python baidu_image_crawler.py \
    --keyword "临时指示牌立式" \
    --output "/data/database/standbaseDetection/baidu_standbase2_images" \
    --count 2000 \
    
    --delay 1
    

python baidu_image_crawler.py \
    --keyword "玻璃门" \
    --output "/data/database/glassobstacleDetection/baidu_glassobstacle_images_3" \
    --count 2000


python baidu_image_crawler.py --keyword "地面塑料袋" --output "/data/datasets/plasticbag" --count 200

python baidu_image_crawler.py --keyword "地面液体污渍" --output "/data/datasets/liquid" --count 200

python baidu_image_crawler.py --keyword "地面电源线" --output "/data/datasets/wire" --count 200    
    
    
    

"""

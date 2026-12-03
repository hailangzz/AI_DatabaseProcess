import time

import boto3
from botocore.config import Config

BUCKET = "robot-ai-platform"
PREFIX = "datasets/wire_detection/source/images/"

config = Config(
    connect_timeout=5,
    read_timeout=30,
    retries={
        "max_attempts": 3,
        "mode": "standard"
    }
)

client = boto3.client(
    "s3",
    region_name="ap-northeast-1",
    config=config
)

print("开始测试 S3 分页请求...\n")

token = None

for i in range(10):

    params = {
        "Bucket": BUCKET,
        "Prefix": PREFIX,
        "MaxKeys": 1000
    }

    if token:
        params["ContinuationToken"] = token

    start = time.perf_counter()

    response = client.list_objects_v2(**params)

    elapsed = time.perf_counter() - start

    metadata = response["ResponseMetadata"]
    headers = metadata.get("HTTPHeaders", {})

    print(
        f"第 {i + 1:02d} 页 | "
        f"耗时: {elapsed:.2f}s | "
        f"HTTP: {metadata['HTTPStatusCode']} | "
        f"文件: {len(response.get('Contents', []))} | "
        f"重试次数: {metadata.get('RetryAttempts', 0)} | "
        f"响应大小: {headers.get('content-length', '未知')} | "
        f"请求ID: {metadata.get('RequestId')}"
    )

    if not response.get("IsTruncated"):
        print("\n所有文件扫描完毕。")
        break

    token = response.get("NextContinuationToken")

print("\n测试结束")

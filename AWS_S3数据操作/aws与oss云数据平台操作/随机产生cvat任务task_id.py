import hashlib
import random
import string
import time


def generate_custom_hash():
    """
    基于当前时间戳生成格式为 '8chars-6chars-4chars' 的随机哈希编码
    示例: 8tgllll-yhhdff-qaz2
    """
    # 1. 获取当前高精度时间戳 (包含毫秒)
    timestamp = str(time.time())

    # 2. 加入随机盐值，确保同一毫秒内多次调用也能生成不同的哈希
    salt = ''.join(random.choices(string.ascii_letters + string.digits, k=16))

    # 3. 将时间戳与盐值拼接后，使用 SHA-256 生成哈希摘要
    raw_string = timestamp + salt
    hash_object = hashlib.sha256(raw_string.encode('utf-8'))
    hash_hex = hash_object.hexdigest()  # 获取16进制字符串 (0-9, a-f)

    # 4. 为了增加字符的丰富度（不仅是a-f），我们结合 base36 风格的字符池
    # 这里我们直接用随机数从完整的小写字母+数字池中提取，但用哈希值作为伪随机种子
    char_pool = string.ascii_lowercase + string.digits

    # 将哈希值转换为整数作为随机种子
    seed = int(hash_hex[:8], 16)
    rng = random.Random(seed)

    # 5. 按照 8-6-4 的格式截取/生成字符
    part1 = ''.join(rng.choices(char_pool, k=8))
    part2 = ''.join(rng.choices(char_pool, k=6))
    part3 = ''.join(rng.choices(char_pool, k=4))

    # 6. 拼接并返回
    return f"{part1}-{part2}-{part3}"


# --- 测试运行 ---
if __name__ == "__main__":
    print("生成的随机哈希编码：")
    for _ in range(5):
        print(generate_custom_hash())

import os


def rename_files(directory, old_str, new_str):
    for filename in os.listdir(directory):
        if old_str in filename:
            new_name = filename.replace(old_str, new_str)

            old_path = os.path.join(directory, filename)
            new_path = os.path.join(directory, new_name)

            os.rename(old_path, new_path)
            print(f"{filename} -> {new_name}")


if __name__ == "__main__":
    dir_path = "/data/database/glassobstacleDetection/baidu_glassobstacle_images_2/images"
    rename_files(dir_path, "window_with_glass_public_2_", "玻璃窗_")

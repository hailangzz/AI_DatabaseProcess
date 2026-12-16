import utils.util as util

# 将项目使用的，各部分样本集，统一存放至一个训练集目录

if __name__ == '__main__':
    # part_database_origin_path = r"/data/AITotal_SegmentDatabase/wireDatabaseSegment/"
    # src_img_dir = part_database_origin_path+"/images/train"
    # src_label_dir = part_database_origin_path+"/labels/train"

    part_database_origin_path = r"/data/database/aws_origin_sample/sam3_glassobstacle_train_dataset/filtered_dataset/success_train_images/segment_database_augmentor_1120_batch1/"
    src_img_dir = part_database_origin_path + "/images"
    # src_label_dir = part_database_origin_path + "/yolov8_labels/seg"
    src_label_dir = part_database_origin_path + "/labels"

    dst_img_dir = "/data/database/AITotal_SegmentDatabase/glassobstacleDatabaseSegment/date_20261120/images/train"
    dst_label_dir = "/data/database/AITotal_SegmentDatabase/glassobstacleDatabaseSegment/date_20261120/labels/train"

    util.copy_yolo_dataset(src_img_dir, src_label_dir, dst_img_dir, dst_label_dir)

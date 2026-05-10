import csv
import json
import os
import random
import shutil

import pandas as pd
from PIL import Image, ImageDraw

PADDING = 10

def crop_square_region(image_path, x, y, r, output_path):
    # 打开图像
    image = Image.open(image_path)

    # 计算正方形的边界
    left = x - r
    top = y - r
    right = x + r
    bottom = y + r

    # 进行裁剪
    cropped_image = image.crop((left, top, right, bottom))

    # 保存裁剪后的图像
    cropped_image.save(output_path)

    # 返回裁剪后的图像对象
    return cropped_image


def make_bbox(center, radius):
    x, y = center
    r = radius + 10
    return [x-r, y-r, x+r, y+r]


def make_annotation(objects, output_path):
    # 输出json文件
    with open(output_path + '.json', 'w') as f:
        json.dump({'objects': objects}, f)


def create_circular_mask(image_size, center, radius, output_path):
    width, height = image_size
    center_x, center_y = center[0], center[1]

    # 创建一个空白的 mask 图像，初始值为 0 (背景)
    mask = Image.new('L', (width, height), 0)

    # 创建一个 ImageDraw 对象
    draw = ImageDraw.Draw(mask)

    # 绘制圆形，填充前景颜色 (值为 1)
    draw.ellipse((center_x - radius, center_y - radius, center_x + radius, center_y + radius), fill=1)

    # 保存生成的 mask 图像
    if not os.path.exists(os.path.dirname(output_path)):
        os.makedirs(os.path.dirname(output_path))
        
    mask.save(output_path)


def create_fresh_directory(path):
    # 如果目录存在，先删除它
    if os.path.exists(path):
        shutil.rmtree(path)
    # 创建新的目录
    os.makedirs(path)
    

def make_dateset(sub_root, label_filename, path_split = False, radius=None):
    train_dir = os.path.join(sub_root, 'smp_train')
    test_dir = os.path.join(sub_root, 'smp_test')
    train_annotations_dir = os.path.join(sub_root, 'smp_train_annotations')
    test_annotations_dir = os.path.join(sub_root, 'smp_test_annotations')
    
    create_fresh_directory(train_dir)
    create_fresh_directory(train_annotations_dir)
    create_fresh_directory(test_dir)
    create_fresh_directory(test_annotations_dir)
    
    image_list = []
    if label_filename.endswith('csv'):
        file_path = os.path.join(sub_root, label_filename)
        df = pd.read_csv(file_path, usecols=['Path', 'X', 'Y', 'R'], index_col=False)
        for row in df.itertuples(index=False):
            image_path = row.Path
            x = row.X
            y = row.Y
            r = row.R
            image_list.append((image_path, x, y, r))
    elif label_filename.endswith('txt'):
        file_path = os.path.join(sub_root, label_filename)
        # 按行读取文件
        with open(file_path, 'r') as f:
            for line in f:
                # 去掉行首尾的空白字符
                line = line.strip()
            
                # 以空白字符分割行数据
                parts = line.split(',')
                if len(parts) < 3 or len(parts) > 4:
                    continue
                
                # 将数据转换为整数
                if path_split:
                    image_path = parts[0] + ',' + parts[1]
                    x = float(parts[2])
                    y = float(parts[3])
                else:
                    image_path = parts[0]
                    x = float(parts[1])
                    y = float(parts[2])
                if radius:
                    r = radius
                else:
                    if path_split:
                        r = float(parts[4])
                    else:
                        r = float(parts[3])
                image_list.append((image_path, x, y, r))
    else:
        raise ValueError('Invalid label type')
    
    for image_path, x, y, r in image_list:
        abs_image_path = os.path.join(sub_root, 'source', image_path)
        x = round(x)
        y = round(y)

        # 截取以X,Y为中心，R为半径的正方形区域
        round_r = round(r)
        bbox = make_bbox((x, y), round_r)
        label = 0
        image = Image.open(abs_image_path)
        image_size = (2 * (round_r + PADDING), 2 * (round_r + PADDING))
        
        # 按概率随机分配到训练集和测试集
        if random.random() < 0.8:
            target = 'train'
        else:
            target = 'test'
                    
        abs_output_image_path = os.path.join(sub_root, 'smp_' + target, image_path)
        
        abs_output_mask_image_path = os.path.join(sub_root, 'smp_' + target + '_annotations', 'masks', image_path)
        annotation_objects = [{'bbox': bbox, 'label': label, 'mask': image_path}]
        
        crop_square_region(abs_image_path, x, y, round_r+PADDING, abs_output_image_path)
        make_annotation(annotation_objects, os.path.join(sub_root, 'smp_' + target + '_annotations', image_path))
        create_circular_mask(image_size, (round_r + PADDING, round_r + PADDING), round_r, abs_output_mask_image_path)
    print(sub_root, ' done! ', len(image_list))


if __name__ == '__main__':
    make_dateset(r'D:/circle_data/source/110', '110_result.csv', path_split=False, radius=None)
    make_dateset(r'D:/circle_data/source/145', '145_result.csv', path_split=False, radius=None)
    make_dateset(r'D:/circle_data/source/149', '149_result.csv', path_split=False, radius=None)
    make_dateset(r'D:/circle_data/source/183', '183_result.csv', path_split=False, radius=None)
    make_dateset(r'D:/circle_data/source/235', 'center.txt', path_split=False, radius=235)
    make_dateset(r'D:/circle_data/source/460', 'center.txt', path_split=False, radius=460)
    make_dateset(r'D:/circle_data/source/ring', 'center.txt', path_split=False, radius=235)
    make_dateset(r'D:/circle_data/source/train20240530', 'center.txt', path_split=True, radius=290)
    make_dateset(r'D:/circle_data/source/train20240613', 'center.txt', path_split=False, radius=None)
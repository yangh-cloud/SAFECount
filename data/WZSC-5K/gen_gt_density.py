import json
import os

import cv2
import numpy as np

def gen_gaussian2d(shape, sigma=1):
    h, w = [_ // 2 for _ in shape]
    y, x = np.ogrid[-h : h + 1, -w : w + 1]
    gaussian = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    gaussian[gaussian < np.finfo(gaussian.dtype).eps * gaussian.max()] = 0
    return gaussian

def draw_gaussian(density, center, radius, k=1, delte=6, overlap="add"):
    diameter = 2 * radius + 1
    gaussian = gen_gaussian2d((diameter, diameter), sigma=diameter / delte)
    gaussian = gaussian / gaussian.sum()
    height, width = density.shape[0:2]
    x, y = center.astype(np.int)
    x = min(x, width - 1)
    y = min(y, height - 1)
    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)
    if overlap == "max":
        masked_density = density[y - top : y + bottom, x - left : x + right]
        masked_gaussian = gaussian[
            radius - top : radius + bottom, radius - left : radius + right
        ]
        np.maximum(masked_density, masked_gaussian * k, out=masked_density)
    elif overlap == "add":
        density[y - top : y + bottom, x - left : x + right] += gaussian[
            radius - top : radius + bottom, radius - left : radius + right
        ]
    else:
        raise NotImplementedError

def _min_dis_global(points):
    dis_min = float("inf")
    for point in points:
        point = point[None, :]
        dis = np.sqrt(np.sum((points - point) ** 2, axis=1))
        dis = sorted(dis)[1] if len(dis) > 1 else dis[0]
        if dis_min > dis:
            dis_min = dis
    return dis_min

def _min_dis_local(point, points):
    point = point[None, :]
    dis = np.sqrt(np.sum((points - point) ** 2, axis=1))
    dis = sorted(dis)[1] if len(dis) > 1 else dis[0]
    return dis

def points2density(points, image_size, max_scale=3.0, max_radius=10.0):
    num_points = points.shape[0]
    density = np.zeros(image_size, dtype=np.float32)
    if num_points == 0:
        return density
    elif num_points == 1:
        radius = max_radius
        for point in points:
            draw_gaussian(density, point, radius, overlap="max")
    else:
        dis_min = _min_dis_global(points)
        for point in points:
            dis = _min_dis_local(point, points)
            dis = min(dis, max_scale * dis_min, max_radius)
            radius = max(3, int(dis))
            draw_gaussian(density, point, radius, overlap="max")
    return density

def main():
    # 路径设置
    data_dir = os.path.join(os.path.dirname(__file__), 'WZSC-5K', 'fsc147_format_384')
    annotations_file = os.path.join(data_dir, 'annotations_with_boxes.json')
    img_dir = os.path.join(data_dir, 'images')
    gt_dir = os.path.join(data_dir, 'gt')
    
    # 创建密度图目录（如果不存在）
    os.makedirs(gt_dir, exist_ok=True)
    
    # 加载标注数据
    print('Loading annotations...')
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    
    # 生成密度图
    print('Generating density maps...')
    count = 0
    for img_id, ann in annotations.items():
        img_name = ann['image_name']
        img_path = os.path.join(img_dir, img_name)
        
        if not os.path.exists(img_path):
            print(f'Warning: Image {img_name} not found')
            continue
        
        # 读取图像获取尺寸
        image = cv2.imread(img_path)
        if image is None:
            print(f'Warning: Could not read {img_name}')
            continue
        image_size = image.shape[0:2]
        
        # 获取点坐标
        points = np.array(ann.get('points', []))
        
        # 生成密度图
        density = points2density(points, image_size, max_scale=3.0, max_radius=10.0)
        
        # 归一化密度图以匹配真实计数
        if points.shape[0] > 0:
            cnt_gt = points.shape[0]
            cnt_cur = density.sum()
            if cnt_cur > 0:
                density = density / cnt_cur * cnt_gt
        
        # 保存密度图
        density_name = os.path.splitext(img_name)[0] + '.npy'
        save_path = os.path.join(gt_dir, density_name)
        np.save(save_path, density)
        
        count += 1
        if count % 100 == 0:
            print(f'Processed {count}/{len(annotations)} images')
    
    print(f'Done! Generated {count} density maps.')

if __name__ == '__main__':
    main()

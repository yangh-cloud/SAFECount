import json
import os

def main():
    # 路径设置
    data_dir = os.path.join(os.path.dirname(__file__), 'WZSC-5K', 'fsc147_format_384')
    annotations_file = os.path.join(data_dir, 'annotations_with_boxes.json')
    split_file = os.path.join(data_dir, 'split.json')
    
    # 加载标注数据
    with open(annotations_file, 'r') as f:
        annotations = json.load(f)
    
    # 加载数据分割
    with open(split_file, 'r') as f:
        split = json.load(f)
    
    # 处理每个数据集划分
    for split_name in ['train', 'val', 'test']:
        output_file = os.path.join(data_dir, f'{split_name}.json')
        image_list = split.get(split_name, [])
        
        print(f'Generating {split_name}.json with {len(image_list)} images...')
        
        with open(output_file, 'w') as f:
            for img_id in image_list:
                if img_id in annotations:
                    ann = annotations[img_id]
                    img_name = ann['image_name']
                    # 生成对应的密度图文件名
                    density_name = os.path.splitext(img_name)[0] + '.npy'
                    # 获取边界框
                    boxes = ann.get('boxes', [])
                    
                    # 写入JSONL格式
                    sample = {
                        'filename': img_name,
                        'density': density_name,
                        'boxes': boxes
                    }
                    f.write(json.dumps(sample) + '\n')
                else:
                    print(f'Warning: Image {img_id} not found in annotations')
    
    print('Done! Meta files generated successfully.')

if __name__ == '__main__':
    main()

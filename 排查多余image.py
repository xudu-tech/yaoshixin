import os

# 请确认这两个路径是否正确
images_dir = r'/medicine\images\train'
labels_dir = r'/medicine\labels\train'

# 获取所有标注文件名（不含扩展名）
label_names = {os.path.splitext(f)[0] for f in os.listdir(labels_dir) if f.endswith('.txt')}

# 找出那些有图片但没对应标注文件的
print("以下图片缺少对应的标注文件：")
for img_file in os.listdir(images_dir):
    if not img_file.endswith('.jpg'):
        continue
    name = os.path.splitext(img_file)[0]
    if name not in label_names:
        print(f"  缺少标注：{img_file}")
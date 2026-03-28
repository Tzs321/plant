import os
import random
import shutil

# 配置路径（根据你的项目结构调整）
ORIGINAL_DIR = "data_set/PlantVillage"      # 原始数据
OUTPUT_DIR = "data_set/plantvillage_split"  # 输出目录

os.makedirs(f"{OUTPUT_DIR}/train", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/val", exist_ok=True)

for class_name in os.listdir(ORIGINAL_DIR):
    src_dir = os.path.join(ORIGINAL_DIR, class_name)
    if not os.path.isdir(src_dir):
        continue
    
    images = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.png'))]
    random.shuffle(images)
    
    # 80% 训练，20% 验证
    split = int(len(images) * 0.8)
    train_files = images[:split]
    val_files = images[split:]
    
    # 创建输出目录
    os.makedirs(f"{OUTPUT_DIR}/train/{class_name}", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/val/{class_name}", exist_ok=True)
    
    # 复制文件
    for f in train_files:
        shutil.copy(os.path.join(src_dir, f), f"{OUTPUT_DIR}/train/{class_name}/{f}")
    for f in val_files:
        shutil.copy(os.path.join(src_dir, f), f"{OUTPUT_DIR}/val/{class_name}/{f}")

print("✅ 数据集划分完成！")
print(f"训练集: {OUTPUT_DIR}/train")
print(f"验证集: {OUTPUT_DIR}/val")
import torch
from torchvision import datasets, transforms
from model import resnet34
import json
import os

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 加载类别索引
    with open('class_indices.json', 'r') as f:
        class_indict = json.load(f)
    num_classes = len(class_indict)

    # 图像预处理（必须和 train.py 一致！）
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载 val 数据集
    val_dataset = datasets.ImageFolder(
        root="data_set/plantvillage_split/val",
        transform=data_transform
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )

    # 创建模型
    model = resnet34(num_classes=num_classes).to(device)
    model.load_state_dict(torch.load("resNet34_plant.pth", map_location=device))
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Validation Accuracy: {accuracy:.2f}%")
    print(f"Correct: {correct} / Total: {total}")

if __name__ == '__main__':
    main()
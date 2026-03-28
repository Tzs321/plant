import os
import json
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
from model import resnet34
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img-path', type=str, required=True, help='path to input image')
    args = parser.parse_args()
    img_path = args.img_path
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 加载并保存原始图像
    assert os.path.exists(img_path), "file: '{}' does not exist.".format(img_path)
    original_img = Image.open(img_path).convert('RGB')
    
    # 预处理图像
    img = data_transform(original_img)
    img = torch.unsqueeze(img, dim=0)  # [N, C, H, W]

    # 读取类别索引
    json_path = './class_indices.json'
    assert os.path.exists(json_path), "file: '{}' does not exist.".format(json_path)
    with open(json_path, "r") as f:
        class_indict = json.load(f)
    num_classes = len(class_indict)

    # 创建模型
    model = resnet34(num_classes=num_classes).to(device)

    # 加载训练好的权重
    weights_path = "./resNet34_plant.pth"  # ✅ 关键修正！
    assert os.path.exists(weights_path), "file: '{}' does not exist.".format(weights_path)
    model.load_state_dict(torch.load(weights_path, map_location=device))

    # 预测
    model.eval()
    with torch.no_grad():
        output = torch.squeeze(model(img.to(device))).cpu()
        predict = torch.softmax(output, dim=0)
        predict_cla = torch.argmax(predict).numpy()

    # 显示结果
    print_res = "class: {}   prob: {:.3f}".format(class_indict[str(predict_cla)], predict[predict_cla].item())
    plt.figure(figsize=(8, 6))
    plt.imshow(original_img)
    plt.title(print_res)
    plt.axis('off')
    
    # 打印所有类别概率
    for i in range(len(predict)):
        print("class: {:30}   prob: {:.3f}".format(class_indict[str(i)], predict[i].item()))
    
    plt.savefig("prediction_result.jpg", bbox_inches='tight')
    print("\nPrediction result saved to prediction_result.jpg")

if __name__ == '__main__':
    main()
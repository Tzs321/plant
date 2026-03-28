<<<<<<< HEAD
# plant

> 基于 PyTorch 的植物病害图像分类模型，使用 PlantVillage （甜椒+马铃薯+番茄子集）数据集训练，**验证准确率高达 98.77%**！

![Training Results](results_plant.jpg)

## 简介

本项目实现了：
- 使用 **ResNet34 + 迁移学习** 对 3 种植物病害进行分类
- 在 **PlantVillage 数据集** 上达到 **98.77% 验证准确率**
- 提供完整的训练、验证、预测流程
- 支持单图预测（整张图需是叶子）与批量推理

适用于农业 AI、智慧农业、课程设计、毕业设计等场景。

## 目录结构

plant/
├── data_set/                  # 数据集
│   ├── PlantVillage/          # 原始数据（38类）
│   └── plantvillage_split/    # 划分后的 train/val
├── class——indices.json        # 类别索引映射
├── model.py                   # ResNet34 模型定义
├── predict.py                 # 单图预测
├── requirements.txt           # 依赖列表
├── resNet34_plant.pth         # 训练好的模型权重（98.77% acc）
├── resnet34-pre.pth           # ImageNet 预训练权重
├── results_plant.jpg           # 训练损失与准确率曲线
├── split_dataset.py           # 自动划分数据集
├── train.py                   # 训练脚本
├── validate.py                # 验证准确率
└── README.md                  # 本文件

## 环境依赖

- Python ≥ 3.8
- PyTorch ≥ 1.12
- torchvision
- PIL, matplotlib, numpy

安装依赖：
```bash
pip install -r requirements.txt

## 使用说明
1.Anaconda PowerShell Prompt 调至cv环境: conda activate cv
2.准备数据：plantvillage_split
3.Anaconda PowerShell Prompt 训练模型：python train.py
4.验证模型性能：python validate.py
# 输出: Validation Accuracy: 98.77%
5.预测单张图片：python predict.py --img-path your_leaf_image.jpg

import json
import os

import numpy as np
import torch
import torch.optim as optim
import torchvision
import transforms as T
import utils
from engine import train_one_epoch
from PIL import Image, ImageDraw
from torchvision.models.detection import (MaskRCNN_ResNet50_FPN_Weights,
                                          maskrcnn_resnet50_fpn)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

batch_size = 2
device = torch.device(
    'cuda') if torch.cuda.is_available() else torch.device('cpu')

# 自定义数据集和转换函数
class MASKRCNNDataset(torch.utils.data.Dataset):
    def __init__(self, root, transforms=None):
        self.root = root
        self.transforms = transforms
        self.data = []

        # 遍历所有文件夹，存储图片和注释路径
        for folder in os.listdir(root):
            image_folder = os.path.join(root, folder, "train")
            annotation_folder = os.path.join(root, folder, "train_annotations")
            images = list(sorted(os.listdir(image_folder)))
            annotations = list(sorted(os.listdir(annotation_folder)))

            for img, ann in zip(images, annotations):
                self.data.append(
                    (os.path.join(image_folder, img), os.path.join(annotation_folder, ann)))

    def __getitem__(self, idx):
        img_path, annotation_path = self.data[idx]
        img = Image.open(img_path).convert("RGB")

        with open(annotation_path) as f:
            annotation = json.load(f)

        boxes = []
        labels = []
        masks = []

        for obj in annotation['objects']:
            boxes.append(obj['bbox'])
            labels.append(obj['label'])
            # 假设每个对象都有一个对应的掩码图像文件
            mask_path = os.path.join(os.path.dirname(annotation_path), "masks", obj['mask'])
            mask = Image.open(mask_path)
            masks.append(torch.tensor(np.array(mask), dtype=torch.uint8))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        masks = torch.stack(masks, dim=0)

        image_id = torch.tensor([idx])
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        iscrowd = torch.zeros((len(boxes),), dtype=torch.int64)

        target = {}
        target["boxes"] = boxes
        target["labels"] = labels
        target["masks"] = masks
        target["image_id"] = image_id
        target["area"] = area
        target["iscrowd"] = iscrowd

        if self.transforms is not None:
            img, target = self.transforms(img, target)

        return img, target

    def __len__(self):
        return len(self.data)

    def load_annotation(self, path):
        import json
        with open(path) as f:
            annotation = json.load(f)
        return annotation


def get_transform(train):
    transforms = []
    transforms.append(T.PILToTensor())
    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))
    return T.Compose(transforms)


def get_dataset(train_data_path, test_data_path):
    # 加载训练集和测试集
    dataset = MASKRCNNDataset(train_data_path, get_transform(train=True))
    dataset_test = MASKRCNNDataset(test_data_path, get_transform(train=False))

    # 将数据集包装在 PyTorch DataLoader 中
    data_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=4,
        collate_fn=utils.collate_fn
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, batch_size=batch_size, shuffle=False, num_workers=4,
        collate_fn=utils.collate_fn
    )

    return data_loader, data_loader_test


def get_model_instance_segmentation(num_classes, weights):
    # 加载预训练的 Mask R-CNN 模型
    if weights == 'default':
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
    else:
        weights = None
    model = maskrcnn_resnet50_fpn(weights=weights, progress=True)

    # 获取分类器的输入特征数
    in_features = model.roi_heads.box_predictor.cls_score.in_features

    # 替换预训练模型的头部
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # 获取掩码分类器的输入特征数
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256

    # 替换掩码分类器的头部
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask,
                                                       hidden_layer,
                                                       num_classes)
    return model


def train(train_data_loader, data_loader_test):
    # 我们的模型只有两个类：背景和目标类
    num_classes = 2
    model = get_model_instance_segmentation(num_classes, 'default')
    model.to(device)

    # 构建优化器
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.SGD(params, lr=0.005, momentum=0.9, weight_decay=0.0005)

    # 和每 3 个 epoch 学习率降低 10 倍的学习率调度器
    lr_scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=3, gamma=0.1)

    num_epochs = 5

    for epoch in range(num_epochs):
        model.train()
        count = 0
        for images, targets in train_data_loader:
            images = list(image.to(device) for image in images)
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            
            optimizer.zero_grad()
            losses.backward()
            optimizer.step()
            print(f"Count: {count}")
            count += 1
        
        lr_scheduler.step()

        print(f"Epoch: {epoch}, Loss: {losses.item()}")
        # 在测试集上评估模型
        # evaluate(model, data_loader_test, device=device)

    torch.save(model.state_dict(), 'mask_rcnn.pth')


if __name__ == '__main__':
    train_data_path = r'D:/circle_data/source'
    test_data_path = r'D:/circle_data/source'
    data_loader, data_loader_test = get_dataset(train_data_path, test_data_path)
    train(data_loader, data_loader_test)
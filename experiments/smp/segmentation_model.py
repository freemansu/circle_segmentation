import json
import os
import shutil
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from PIL import Image
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DATASET_ROOT = r'D:/circle_data/source'
PADDING = 10

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
class SegmentationDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.data = []

        # 遍历所有文件夹，存储图片和注释路径
        for folder in os.listdir(root):
            image_folder = os.path.join(root, folder, "smp_train")
            masks_folder = os.path.join(root, folder, "smp_train_annotations", 'masks')
            images = list(sorted(os.listdir(image_folder)))
            masks = list(sorted(os.listdir(masks_folder)))

            for img, ann in zip(images, masks):
                self.data.append(
                    (os.path.join(image_folder, img), os.path.join(masks_folder, ann)))
                
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, mask_path = self.data[idx]
        image = Image.open(img_path).convert("RGB")
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")  # Grayscale mask

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask


transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

def train(path_to_root, transform):
    train_dataset = SegmentationDataset(path_to_root, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

    model = smp.DeepLabV3Plus(
        encoder_name="resnet34",  # choose encoder, e.g. mobilenet_v2 or efficientnet-b7
        encoder_weights="imagenet",  # use `imagenet` pre-trained weights for encoder initialization
        in_channels=3,  # model input channels (1 for gray-scale images, 3 for RGB, etc.)
        classes=1,  # model output channels (number of classes in your dataset)
    )

    # 使用二元交叉熵损失
    loss_fn = nn.BCEWithLogitsLoss()
    # 使用 Adam 优化器
    optimizer = Adam(model.parameters(), lr=0.001)

    num_epochs = 8
    model.to(device)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")
    
    # 保存模型
    torch.save(model.state_dict(), 'model.pth')


def predict(model, image, device):
    image = image.to(device).unsqueeze(0)
    with torch.no_grad():
        output = model(image)
        output = torch.sigmoid(output)
        output = output.squeeze(0).squeeze(0)
    return output.cpu().numpy()


def hough_circle(gray_image, radius):
    # 霍夫圆检测
    circles = cv2.HoughCircles(gray_image, cv2.HOUGH_GRADIENT,
                               dp=1.0,
                               minDist=radius,
                               param1=50,
                               param2=30,
                               minRadius=radius-10,
                               maxRadius=radius+10)
    
    # 获取检测到的圆的x,y坐标和半径
    if circles is not None:
        return circles[0]

    return None

def test(model, sub_root):
    # 加载测试图像并进行推理
    
    test_image_dir = os.path.join(sub_root, 'smp_test')
    test_annotation_dir = os.path.join(sub_root, 'smp_test_annotations')
    
    # 画出检测到的圆, 图片为test_image_path的拷贝
    out_dir = os.path.join(sub_root, 'output')
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
            
    # 创建新的目录
    os.makedirs(out_dir)
        
    # 遍历test_image_dir目录下的所有文件
    for file in os.listdir(test_image_dir):
        test_image_path = os.path.join(test_image_dir, file)
        test_annotation_path = os.path.join(test_annotation_dir, file+'.json')
        test_image = Image.open(test_image_path).convert("RGB")
        test_image = transform(test_image).to(device)
        
        # 计算推理时间
        start = time.time()
        output_mask = predict(model, test_image, device)
        
        # 加载test_annotation_path json文件
        # 读取json文件，获取mask
        ann_data = {}
        with open(test_annotation_path, 'r') as file:
            data = json.load(file)
            ann_data = data['objects'][0]
       
        test_image = Image.open(test_image_path).convert("RGB")
        image_size = test_image.size
        round_r = image_size[1] // 2 - PADDING
        grouth_x = round_r + PADDING + 1
        grouth_y = round_r + PADDING + 1
        
        
        # 保存mask
        gray_image_data  = (output_mask * 255 * 255).astype(np.uint8)
        
        gray_image_data = cv2.resize(gray_image_data, (image_size[0], image_size[1]))
        
        pred_circle = hough_circle(gray_image_data, round_r)
        end = time.time()
        if pred_circle is not None:
            x, y, r = pred_circle[0]
        print(test_image_path, f" Time taken: {end - start:.4f} seconds", x,y,r, grouth_x, grouth_y, round_r)
        
        out_image = cv2.imread(test_image_path, cv2.IMREAD_COLOR)
        gray_image_data = cv2.cvtColor(gray_image_data, cv2.COLOR_GRAY2BGR)
        if pred_circle is not None:
            for circle in pred_circle:
                x, y, r = circle
                cv2.circle(gray_image_data, (round(x), round(y)), round(r), (0, 255, 0), 1)
                cv2.circle(gray_image_data, (grouth_x, grouth_y), round_r, (0, 0, 255), 1)
        
        # 把gray_image_data重叠到out_image中
 
        
        cv2.imwrite(os.path.join(out_dir, 'gray_' + os.path.basename(test_image_path)), gray_image_data)
        # cv2.imwrite(os.path.join(out_dir, os.path.basename(test_image_path)), out_image)


if __name__ == '__main__':
    mode = 'test'
    if mode == 'train':
        train(os.path.join(DATASET_ROOT), transform)
    elif mode == 'test':
        # 从文件加载模型
        model = smp.DeepLabV3Plus(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1
        )
        model.load_state_dict(torch.load('model.pth'))
        model = model.to(device)
        model.eval()
        
        # x = torch.randn(1, 3, 256, 256)
        # scripted_model = torch.jit.trace(model,x)
        # scripted_model.save('model_scripted.pt')
        
        test(model, r'D:/circle_data/source/110')
        test(model, r'D:/circle_data/source/145')
        test(model, r'D:/circle_data/source/149')
        test(model, r'D:/circle_data/source/183')
        test(model, r'D:/circle_data/source/235')
        test(model, r'D:/circle_data/source/460')
        test(model, r'D:/circle_data/source/ring')
        test(model, r'D:/circle_data/source/train20240530')
        test(model, r'D:/circle_data/source/train20240613')
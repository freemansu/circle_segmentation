import os
import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image
import torchvision.transforms as T
from maskrcnn_model import get_model_instance_segmentation

device = torch.device(
    'cuda') if torch.cuda.is_available() else torch.device('cpu')

# 加载图像
def load_image(image_path):
    image = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.ToTensor(),
    ])
    image = transform(image)
    return image.to(device)

# 加载模型
def load_model(model_path):
    model = get_model_instance_segmentation(2, 'None')
    model.load_state_dict(torch.load(model_path))
    model.eval()
    model.to(device)

    return model


def predict(model, image):
    with torch.no_grad():
        res = model([image])
        prediction = model([image])[0]
    return prediction


def plot_image_with_predictions(img, predictions):
    plt.imshow(img.permute(1, 2, 0).cpu().numpy())
    ax = plt.gca()

    for box, label, score, mask in zip(predictions['boxes'], predictions['labels'], predictions['scores'], predictions['masks']):
        if score > 0.5:  # 只显示高置信度的结果
            xmin, ymin, xmax, ymax = box
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin,
                         ymax - ymin, fill=False, color='red', linewidth=2))
            ax.text(xmin, ymin, f'{label.item()}: {score:.2f}', bbox=dict(
                facecolor='yellow', alpha=0.5), fontsize=12, color='black')
            mask = mask > 0.5
            img[mask] = img[mask] * 0.5 + \
                torch.tensor([1, 0, 0], device=img.device) * 0.5  # 红色掩码

    plt.axis('off')
    plt.show()

if __name__ == '__main__':
    model_path = r'maskrcnn/mask_rcnn.pth'
    model = load_model(model_path)
    
    for image in os.listdir(r'D:/SUYU/ttt/110/test'):
        image = load_image(os.path.join(r'D:/SUYU/ttt/110/test', image))
    
        prediction = predict(model, image)
        plot_image_with_predictions(image, prediction)
    pass

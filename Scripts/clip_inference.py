import os
import json
import torch
import clip
from PIL import Image
import argparse
import numpy as np

def main():
    # 解析命令行参数（不变）
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--clip_device", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--labels", required=True)
    args = parser.parse_args()

    # 解析标签列表（不变）
    labels = args.labels.split(",")
    all_labels = labels + [args.target]  # 合并负标签和目标类别
    target_idx = all_labels.index(args.target)  # 目标类别索引

    # 加载 CLIP 模型（不变）
    device = args.clip_device
    model, preprocess = clip.load("ViT-B/32", device=device)
    model.eval()

    # 读取渲染图像（不变）
    image_paths = [
        os.path.join(args.image_dir, f) 
        for f in os.listdir(args.image_dir) 
        if f.endswith(".png") and f.startswith("img_")
    ]
    image_paths.sort()
    images = [Image.open(p).convert("RGB") for p in image_paths]
    image_names = [os.path.basename(p) for p in image_paths]

    # 预处理图像并推理（核心：定义 preds）
    with torch.no_grad():
        # 图像特征
        image_input = torch.stack([preprocess(img) for img in images]).to(device)
        image_features = model.encode_image(image_input)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # 文本特征（所有标签）
        text_inputs = torch.cat([clip.tokenize(f"a photo of a {c}") for c in all_labels]).to(device)
        text_features = model.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # 计算相似度（图像-文本）并定义 preds
        similarities = (100.0 * image_features @ text_features.T).softmax(dim=-1)
        preds = similarities.cpu().numpy()  # 关键：定义 preds 为 numpy 数组

    # 解析预测结果（不变）
    preds_per_imgs = []
    for img_idx in range(len(images)):
        top_idx = preds[img_idx].argmax()
        top_label = all_labels[top_idx]
        top_conf = float(preds[img_idx][top_idx])  # 转为 float
        preds_per_imgs.append([(img_idx, top_label, top_conf)])

    # 统计每个类别的平均置信度（不变）
    pred_classes = {}
    for img_preds in preds_per_imgs:
        pred = img_preds[0]
        label = pred[1]
        conf = pred[2]
        if label not in pred_classes:
            pred_classes[label] = [conf, 1]
        else:
            pred_classes[label][0] = float((pred_classes[label][0] * pred_classes[label][1] + conf) / (pred_classes[label][1] + 1))
            pred_classes[label][1] += 1

    # 找到预测次数最多的类别（不变）
    max_key = max(pred_classes, key=lambda k: pred_classes[k][1])

    # 计算目标类别的平均置信度（此时 preds 已定义）
    avg_target_conf = float(preds[:, target_idx].mean())

    # 计算奖励（不变）
    reward = float(-avg_target_conf)

    # 构造返回结果（不变）
    result = {
        "noise_imgs": image_names,
        "maxKey": max_key,
        "pred_classes": pred_classes,
        "reward": reward,
        "info": {
            "Target": args.target,
            "Predicted": max_key,
            "Num_Imgs": len(images),
            "Avg_Target_Conf": avg_target_conf
        }
    }

    print(json.dumps(result))
    del model, image_features, text_features, similarities, preds
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
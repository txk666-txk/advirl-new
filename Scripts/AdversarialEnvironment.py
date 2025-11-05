from helper import save_images
import subprocess
import time
import sys
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from PIL import Image
import os
import torch

class InstantNGPEnv(gym.Env):
    def __init__(self, classifier_model, nerf_model, args, labels):
        super().__init__()  # 调用父类初始化

        # --------------------------
        # 1. 基础参数初始化（从args获取，统一变量名）
        # --------------------------
        self.num_imgs = args.num_imgs  # 图像数量（如5）
        self.img_height = args.image_height  # 图像高度（从命令行获取，如224）
        self.img_width = args.image_width    # 图像宽度（从命令行获取，如224）
        self.images_output_path = args.output_image_folder  # 渲染图像保存路径
        self.clip_device = args.clip_device  # CLIP设备（如cuda:0）

        # NeRF相关参数
        self.nerf_model = nerf_model
        self.input_saved_nerf_file_path = args.input_saved_nerf_file_path  # 输入NeRF模型路径
        self.output_saved_nerf_file_path = args.output_saved_nerf_file_path  # 输出NeRF模型路径
        self.transforms_path = args.transforms_path  # 原始相机参数路径
        self.output_transforms_path = args.output_transforms_path  # 输出相机参数路径

        # CLIP与奖励相关参数
        self.classifier_model = classifier_model
        self.labels = labels
        self.negative_labels = args.negative_labels  # 负标签（如apple, orange）
        self.target = args.target_class  # 目标类别（如else）
        self.true_class = args.true_class  # 真实类别（如truck）
        # 补充标签列表（确保目标类别和真实类别在标签中）
        if self.target not in self.labels:
            self.labels.append(self.target)
        if self.true_class not in self.negative_labels:
            self.negative_labels.append(self.true_class)

        # 奖励系数
        self.total_reward = 0
        self.epochs = 0
        self.path_to_og_images = args.input_image_folder
        self.theta_0 = args.theta_0
        self.theta_1 = args.theta_1
        self.theta_2 = args.theta_2

        # 其他参数
        self.path_to_og_images = args.input_image_folder
        self.path_to_og_images = args.input_image_folder  # 原始图像路径
        self.total_reward = 0  # 累计奖励
        self.epochs = 0  # 迭代次数

        # --------------------------
        # 2. 加载NeRF数据
        # --------------------------
        self.data_loaded, self.feature_grid = self.nerf_model.loadNeRFData()
        self.ground_truth_imgs = []  # 地面真值图像（按需加载）

        # --------------------------
        # 3. 定义动作空间和观测空间（关键：确保与step返回值匹配）
        # --------------------------
        # 动作空间：基于feature_grid的形状（修改特征网格的动作）
        self.action_space = spaces.Box(
            low=-0.01,
            high=0.01,
            shape=self.feature_grid.shape,  # 与特征网格形状一致
            dtype=np.float32
        )

        # 观测空间：(num_imgs, 高, 宽, 3)，uint8类型（0-255像素）
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(self.num_imgs, self.img_height, self.img_width, 3),
            dtype=np.uint8
        )
        print(f"观测空间定义的形状: {self.observation_space.shape} 数据类型: {self.observation_space.dtype}")

        # --------------------------
        # 4. 关键：获取虚拟环境Python路径（确保子进程调用正确）
        # --------------------------
        self.venv_python = sys.executable  # 例如：/home/hdda/txk/AdvIRL/advirl-env/bin/python
        print(f"虚拟环境Python路径: {self.venv_python}")

    def reset(self, seed=None, options=None):
        """环境重置方法（修复大小写问题）"""
        super().reset(seed=seed)  # 父类重置（Gymnasium要求）
        print("Resetting environment...")
        self.total_reward = 0
        self.epochs += 1
        
        # 加载原始图像作为初始观测（修复：Num_Imgs→num_imgs）
        list_dir = os.listdir(self.path_to_og_images)
        list_dir = [f for f in list_dir if f.endswith(('.png', '.jpg'))]
        list_dir.sort()  # 确保图像顺序一致
        
        # 修复：self.Num_Imgs → self.num_imgs
        loaded_obs = []
        for i in range(min(self.num_imgs, len(list_dir))):  # 避免索引越界
            img_path = os.path.join(self.path_to_og_images, list_dir[i])
            with Image.open(img_path).convert("RGB") as img:
                # 修复：ImageWidth→img_width，ImageHeight→img_height
                img_resized = img.resize((self.img_width, self.img_height))
                img_np = np.array(img_resized, dtype=np.uint8)
                loaded_obs.append(img_np)
        
        # 确保观测形状与定义一致
        observation = np.stack(loaded_obs, axis=0)
        observation = np.clip(observation, 0, 255).astype(np.float32) / 255.0
        print(f"reset完成，初始观测形状: {observation.shape}")
        return observation, {}
    
    def calc_mse(self, og_imgs, rendered_imgs):
        squared_diff = (og_imgs - rendered_imgs) ** 2
        mse = np.mean(squared_diff)

        # Returns the maximum MSE. Penalize the agent for high mse score.
        return mse.max()

    def get_reward(self, originalImage, renderedImage, predicted, all_classes):
    # 1. MSE惩罚（theta_2应为负数，限制图像过度变形）
        mse = self.calc_mse(originalImage, renderedImage)
        mse_penalty = -self.theta_2 * mse  # 论文公式：-MSE×theta2
        
        # 2. 目标类别奖励（ theta_0 鼓励目标类预测）
        top1_name = predicted[1]
        top1_conf = predicted[2]
        top1_count = predicted[0]
        
        target_reward = 0.0
        if top1_name == self.target:
            # 目标类预测：按置信度和数量奖励
            target_reward = self.theta_0 * (top1_conf + top1_count / self.num_imgs)
        elif top1_name in self.negative_labels:
            # 负标签惩罚
            target_reward = self.theta_1 * top1_count
        
        # 总奖励 = 目标奖励 + MSE惩罚
        total_reward = target_reward + mse_penalty
        print(f"Step Reward: {total_reward:.4f} (目标类奖励: {target_reward:.4f}, MSE惩罚: {mse_penalty:.4f})")
        return total_reward

    def modify_imgs(self):
        noisy_imgs = []
        self.ground_truth_imgs = []
        generated = []
        # 过滤生成图像目录中的非图像文件
        image_extensions = ['.png', '.jpg', '.jpeg']
        for filename in os.listdir(self.images_output_path):
            if os.path.splitext(filename)[1].lower() in image_extensions:
                generated.append(filename)
        # 加载生成的图像并缩放
        for i in range(min(self.num_imgs, len(generated))):  # 避免索引越界
            # 加载生成的图像并缩放到目标尺寸
            output_adv = Image.open(os.path.join(self.images_output_path, generated[i]))
            output_adv = output_adv.resize((self.image_width, self.image_height), Image.LANCZOS)
            noisy_imgs.append(output_adv)
            # 同步更新 ground_truth_imgs（确保与生成图像数量匹配）
            if i < len(os.listdir(self.path_to_og_images)):
                gt_img = Image.open(f"{self.path_to_og_images}{os.listdir(self.path_to_og_images)[i]}")
                gt_img = gt_img.resize((self.image_width, self.image_height), Image.LANCZOS)
                self.ground_truth_imgs.append(gt_img)
        self.ground_truth_imgs = np.array(self.ground_truth_imgs)
        return noisy_imgs

    def pred_labels(self):
        try:
            pred_classes = {}
            # 重新绑定设备并清理缓存
            torch.cuda.set_device(self.classifier.device)
            torch.cuda.empty_cache()
            
            # 关键修正：先获取 noise_imgs，再使用
            noise_imgs = self.modify_imgs()  # 移到预测之前，确保变量已定义
            
            # 调用 CLIP 预测（此时 noise_imgs 已赋值）
            preds_per_imgs, avg_target_conf = self.classifier.predict(noise_imgs, self.target, self.labels, top=1)

            # 遍历预测结果，统计每个类别的平均置信度
            for i in range(len(preds_per_imgs)):
                pred = preds_per_imgs[i][0]  # 获取预测元组
                # 更新预测类别字典
                if pred[1] not in pred_classes:
                    pred_classes[pred[1]] = [pred[2], 1]  # [平均置信度, 计数]
                else:
                    # 累计并更新平均置信度
                    pred_classes[pred[1]][0] = (pred_classes[pred[1]][0] * pred_classes[pred[1]][1] + pred[2]) / (pred_classes[pred[1]][1] + 1)
                    pred_classes[pred[1]][1] += 1

            # 找到预测次数最多的类别
            maxKey = str(max(pred_classes, key=lambda x: pred_classes[x][1]))

            # 保存图像
            save_images(noise_imgs, self.images_output_path, maxKey, self.target, preds_per_imgs, pred_classes, self.negative_labels)
            # 计算奖励
            reward = self.get_reward(self.ground_truth_imgs, np.array(noise_imgs), [pred_classes[maxKey][1], maxKey, pred_classes[maxKey][0]], pred_classes)

            print(f"Average confidence {avg_target_conf} in target class {self.target}")

            # 构建信息字典
            info = {
                "Target": self.target,
                "Predicted": maxKey,
                "Num_Imgs": pred_classes[maxKey][1],
                "Confidence": pred_classes[maxKey][0],
                "Epochs": self.epochs,
                "reward": reward
            }
            self.info = info
            torch.cuda.set_device(self.clip_device)
            torch.cuda.empty_cache()
            return noise_imgs, maxKey, pred_classes, reward, info
        
        except Exception as e:
            raise

    def step(self, action):
        """环境交互方法（修复大小写问题）"""
        try:
            self.feature_grid = self.feature_grid + action  # 动作叠加到原始参数
        # 1.2 限制参数范围（防止NeRF崩溃，需与原模型参数范围匹配）
            self.feature_grid = np.clip(self.feature_grid, -1.0, 1.0)  
        # 1.3 保存修改后的NeRF模型（供后续渲染使用）
            self.nerf_model.SaveParameters(self.data_loaded, self.feature_grid)
        # 1.4 更新渲染用的模型路径（下一轮用修改后的模型）
            self.input_saved_nerf_file_path = self.output_saved_nerf_file_path
            # --------------------------
            # 1. 分批渲染图像（符合论文1-25节：Instant-NGP渲染3D观测）
            # --------------------------
            loaded_obs = []
            for img_idx in range(self.num_imgs):
                # 渲染命令：使用虚拟环境Python，参数与论文1-48节硬件分工逻辑适配（若多GPU可加--gpu_id）
                render_cmd = [
                    self.venv_python,
                    "render_nerf.py",
                    "--input_snapshot", self.input_saved_nerf_file_path,
                    "--output_dir", self.images_output_path,
                    "--transforms_path", self.transforms_path,
                    "--num_imgs", "1",  # 单次渲染1张，降低显存占用（适配论文硬件逻辑）
                    "--img_idx", str(img_idx),
                    "--width", str(self.img_width),
                    "--height", str(self.img_height),
                    "--gpu_id", "1"
                ]
                render_result = subprocess.run(render_cmd, capture_output=True, text=True)
                if render_result.returncode != 0:
                    raise RuntimeError(
                        f"渲染第{img_idx}张失败！\n命令：{' '.join(render_cmd)}\n错误：{render_result.stderr}"
                    )
                
                # 加载并处理单张渲染图像（符合论文1-25节“生成观测图像”逻辑）
                img_name = f"img_{img_idx}.png"
                img_path = os.path.join(self.images_output_path, img_name)
                if not os.path.exists(img_path):
                    raise FileNotFoundError(f"渲染图像不存在：{img_path}")
                
                with Image.open(img_path).convert("RGB") as img:
                    img_resized = img.resize((self.img_width, self.img_height))
                    img_np = np.array(img_resized, dtype=np.uint8)
                    loaded_obs.append(img_np)
            
            # 构建观测值：形状为(num_imgs, height, width, 3)（完全匹配论文1-29节观测空间定义）
            observation = np.stack(loaded_obs, axis=0)
            observation = np.clip(observation, 0, 255).astype(np.float32) / 255.0
            print(f"实际观测值形状: {observation.shape} 数据类型: {observation.dtype}")
            
            valid_labels = list(set(self.negative_labels + [self.true_class]))
            infer_cmd = [
                self.venv_python,
                "clip_inference.py",
                "--image_dir", self.images_output_path,
                "--clip_device", self.clip_device,
                "--target", self.target,
                "--labels", ",".join(valid_labels)
            ]
            infer_result = subprocess.run(infer_cmd, capture_output=True, text=True)
            if infer_result.returncode != 0:
                raise RuntimeError(
                    f"CLIP推理失败！\n命令：{' '.join(infer_cmd)}\n错误：{infer_result.stderr}"
                )
            
            # 解析推理结果（符合论文1-30节奖励计算逻辑：用CLIP结果生成reward）
            pred_result = json.loads(infer_result.stdout)
            reward = pred_result.get("reward", 0.0)
            self.total_reward += reward
            info = {
                "total_reward": self.total_reward,
                "pred_classes": pred_result.get("pred_classes", []),
                "max_key": pred_result.get("maxKey", ""),
                "Target": self.target,
                "Predicted": pred_result.get("maxKey", ""),
                "Confidence": pred_result["info"].get("Avg_Target_Conf", 0.0),
                "Num_Imgs": pred_result.get("Num_imgs", 0),
                "reward": reward
            }
            self.info = info
            # --------------------------
            # 4. 返回标准格式（符合Gymnasium要求，且观测值匹配论文模型输入）
            # --------------------------
            terminated = False  # 可后续结合论文1-69节“目标攻击终止条件”补充（如15/20图误分类则终止）
            truncated = False
            return observation, reward, terminated, truncated, info  # 返回预处理后的observation

        except Exception as e:
            print(f"step方法错误：{str(e)}")
            raise
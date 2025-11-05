from stable_baselines3 import PPO
from AdversarialEnvironment import InstantNGPEnv
from NeRF import NeRF_Model  # 保持NeRF模型的基础功能（如加载、修改等）
from helper import generate_transforms, baseline_classification
import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv
import ClipClassifier
import requests
import subprocess
import argparse
import os
import time
import numpy as np 
import torch
from stable_baselines3.common.callbacks import BaseCallback
torch.set_default_dtype(torch.float32)
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
class EarlyStoppingCallback(BaseCallback):
    def __init__(self, check_freq=50, patience=10, min_confidence=0.65, min_reward=-0.1, max_updates=10000, max_time=12*3600):
        super().__init__()
        self.check_freq = check_freq
        self.patience = patience
        self.min_confidence = min_confidence
        self.min_reward = min_reward
        self.max_updates = max_updates
        self.max_time = max_time
        self.best_confidence = 0.0
        self.counter = 0
        self.start_time = time.time()
        self.num_imgs = None

    def _on_training_start(self) -> None:
        # 从环境获取图像数量
        if hasattr(self.training_env, 'envs'):
            self.num_imgs = self.training_env.envs[0].num_imgs

    def _on_step(self) -> bool:
        # 1. 检查最大时间
        if (time.time() - self.start_time) >= self.max_time:
            print(f"早停：超过12小时最大时长")
            return False
        # 2. 检查最大更新次数
        if self.model._n_updates >= self.max_updates:
            print(f"早停：超过{self.max_updates}次最大更新")
            return False
        # 3. 检查环境信息
        if not hasattr(self.training_env, 'envs') or not hasattr(self.training_env.envs[0], 'info'):
            return True
        current_info = self.training_env.envs[0].info
        current_conf = current_info.get("Confidence", 0.0)
        current_num = current_info.get("Num_Imgs", 0)
        current_reward = current_info.get("reward", -1.0)
        # 4. 检查是否达标（5张≥3张，置信度≥0.65）
        达标比例 = current_num / self.num_imgs if self.num_imgs else 0.0
        if 达标比例 >= 0.6 and current_conf >= self.min_confidence:
            print(f"早停：达标！{current_num}/{self.num_imgs}张图误分，置信度{current_conf:.2f}")
            return False
        # 5. 检查是否有改善
        if current_conf > self.best_confidence or current_reward > self.min_reward:
            self.best_confidence = current_conf
            self.counter = 0
        else:
            self.counter += 1
        # 6. 连续无改善
        if self.counter >= self.patience:
            print(f"早停：连续{self.patience}次无改善（当前置信度：{current_conf:.2f}）")
            return False
        return True
def main(parser):
    MAX_UPDATES = 10000
    MAX_TIME = 12 * 3600
    start_time = time.time()
    early_stopping = EarlyStoppingCallback(check_freq=50, patience=20, min_confidence=0.5, min_reward=-0.5)
    args = parser.parse_args()  # 解析命令行参数
    args.venv_python = "/home/hdda/txk/AdvIRL/advirl-env/bin/python"
    if args.clip_device != "cuda:0":
        raise ValueError("论文要求CLIP跑在cuda:0，请设置--clip_device cuda:0")
    # 1. 初始化CLIP分类器
    pretrained_model = ClipClassifier.CLIP_Classifier(args.clip_device)

    # 2. 下载ImageNet标签
    url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
    try:
        response = requests.get(url)
        response.raise_for_status()  # 检查请求是否成功
        labels = response.json()
    except requests.exceptions.RequestException as e:
        print(f"下载标签失败: {e}")
        return

    # 3. 预处理：基线分类和生成变换文件
    baseline_classification(pretrained_model, args.input_image_folder, labels, args.target_class, args.true_class)
    generate_transforms(args.transforms_path, args.output_transforms_path, number_of_transforms=args.num_imgs)

    # 4. 初始化NeRF模型（仅保留基础功能，如加载、修改参数等，渲染交给render_nerf.py）
    nerf_model = NeRF_Model(
        input_snapshot=args.input_saved_nerf_file_path,
        output_snapshot=args.output_saved_nerf_file_path,
        input_image_folder=args.input_image_folder,
        transforms_path=args.output_transforms_path,
        output_image_folder=args.output_image_folder
    )

    # 5. 初始化环境并验证观测空间
    print(f"命令行传入的num_imgs: {args.num_imgs}")
    env = InstantNGPEnv(pretrained_model, nerf_model, args, labels)
    print(f"环境观测空间形状: {env.observation_space.shape}")
    assert env.observation_space.shape == (args.num_imgs, args.image_height, args.image_width, 3), \
        f"观测空间形状错误！预期({args.num_imgs}, {args.image_height}, {args.image_width}, 3)"

    # 6. 用向量环境包装（适配stable-baselines3）
    vec_env = DummyVecEnv([lambda: env])
    print(f"向量环境观测空间形状: {vec_env.observation_space.shape}")
    torch.set_default_dtype(torch.float32)
    import torch.nn as nn
    from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

    # 自定义特征提取器（展平+归一化，解决4D观测值问题）
    class CustomFeaturesExtractor(BaseFeaturesExtractor):
        def __init__(self, observation_space: gym.spaces.Box, features_dim: int = 256):
            super().__init__(observation_space, features_dim)
            # 1. 提取观测空间参数（文档7-25节：多视角图像维度 (5,224,224,3)）
            num_imgs = observation_space.shape[0]
            img_h = observation_space.shape[1]
            img_w = observation_space.shape[2]
            img_channels = observation_space.shape[3]

            # 2. 先定义CNN网络（文档7-29节：先构建特征提取结构，再计算输出）
            self.cnn = nn.Sequential(
                nn.Conv2d(in_channels=num_imgs * img_channels, out_channels=16, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2),
                nn.Flatten()
            )

            # 3. 再定义通道合并逻辑（适配5维观测张量）
            self.channel_merge = lambda x: x.permute(0, 1, 4, 2, 3).reshape(
                -1, num_imgs * img_channels, img_h, img_w
            )

            # 4. 最后计算CNN输出维度（依赖已定义的self.cnn，符合文档7-29节逻辑）
            with torch.no_grad():
                dummy_input = torch.zeros(1, *observation_space.shape, dtype=torch.float32)  # 5维：(1,5,224,224,3)
                merged_dummy = self.channel_merge(dummy_input)  # 4维：(1,15,224,224)
                cnn_output_dim = self.cnn(merged_dummy).shape[1]  # 此时self.cnn已定义，无属性错误

            # 5. 定义全连接层（文档7-36节：适配PPO策略网络输入）
            self.fc = nn.Sequential(
                nn.Linear(cnn_output_dim, 256),
                nn.ReLU(),
                nn.LayerNorm(256),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.LayerNorm(256)
            )

        def forward(self, observations: torch.Tensor) -> torch.Tensor:
            merged_obs = self.channel_merge(observations)
            return self.fc(self.cnn(merged_obs))
    # 7. 初始化PPO代理
    model = PPO(
        "CnnPolicy",
        vec_env,
        device="cuda:0",  # 用GPU加速（解决fps=0），与CLIP共享cuda:0（空闲时）
        learning_rate=1e-5,  # 降低学习率（原3e-4导致策略波动大）
        n_steps=8,  # 增加样本量（原2太少，策略更新不稳定）
        batch_size=8,  # 与n_steps匹配（样本量足够）
        clip_range=0.05,  # 减小裁剪范围（原0.2导致clip_fraction过高）
        max_grad_norm=0.01,  # 增大梯度裁剪阈值（原0.00001导致梯度消失）
        gamma=0.95,  # 折扣因子（稳定奖励累积）
        gae_lambda=0.9,  # GAE梯度估计（改善价值函数拟合）
        ent_coef=0.01,  # 熵正则化（鼓励探索，解决熵值异常）
        policy_kwargs=dict(
            activation_fn=nn.ReLU,
            net_arch=dict(pi=[64, 64], vf=[64, 64]),  # 增加网络复杂度（原64×64太简）
            normalize_images=False,
            log_std_init=-1.0,  # 初始化策略标准差（避免动作分布过宽）
            ortho_init=False,  # 关闭正交初始化（高维空间不稳定）
            features_extractor_class=CustomFeaturesExtractor,  # 用自定义特征提取器
            features_extractor_kwargs=dict(features_dim=256),
        ),
        verbose=1,
)
    early_stopping = EarlyStoppingCallback(
        check_freq=50,
        patience=20,
        min_confidence=0.65,
        min_reward=-0.5,
        max_updates=MAX_UPDATES,
        max_time=MAX_TIME,
    )

    try:
        # 启动训练：model.learn自动处理交互、更新、早停
        model.learn(
            total_timesteps=MAX_UPDATES,
            callback=early_stopping,
            reset_num_timesteps=False,
            progress_bar=True  # 显示训练进度，直观观察fps
        )
    finally:
        # 训练结束后统一执行最终渲染+显存清理
        render_final_outputs(args)
        torch.cuda.empty_cache()
        vec_env.close()
        print("训练完成，最终结果已保存")


def render_final_outputs(args):
    """调用render_nerf.py渲染最终结果（封装成函数，避免重复代码）"""
    for img_idx in range(args.num_imgs):
        render_cmd = [
            args.venv_python,
            "render_nerf.py",
            "--input_snapshot", args.output_saved_nerf_file_path,   # 若用修改后的模型，替换为args.output_saved_nerf_file_path
            "--output_dir", args.output_image_folder,
            "--transforms_path", args.output_transforms_path,
            "--num_imgs", str(args.num_imgs),
            "--img_idx", str(img_idx), 
            "--width", str(args.image_width),
            "--height", str(args.image_height),
            "--gpu_id", "1"
        ]

        try:
            result = subprocess.run(
                render_cmd,
                check=True,
                capture_output=True,
                text=True
            )
            print(f"渲染成功: {args.output_image_folder}")
        except subprocess.CalledProcessError as e:
            print(f"渲染失败！错误输出: {e.stderr}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AdvIRL agent")
    # CLIP相关
    parser.add_argument("--clip_device", default="cuda:0", type=str, help="CLIP运行设备（如cuda:1）")
    parser.add_argument(
        "--venv_python", 
        type=str, 
        required=False, 
         default="/home/hdda/txk/AdvIRL/advirl-env/bin/python", 
        help="Path to the virtual environment's Python executable (e.g., /path/to/advirl-env/bin/python)"
    )
    # 图像路径相关
    parser.add_argument("--input_image_folder", default="../BananaScene/Output/", type=str, help="原始图像文件夹（用于NeRF训练）")
    parser.add_argument("--output_image_folder", default="../BananaScene/AdvOut/", type=str, help="对抗样本输出文件夹")
    parser.add_argument("--adversarial_noise_output_folder", default="./", type=str, help="对抗噪声存储目录")
    parser.add_argument("--image_width", default=800, type=int, help="NeRF渲染图像宽度")
    parser.add_argument("--image_height", default=800, type=int, help="NeRF渲染图像高度")
    parser.add_argument("--adversarial_noise_resize", default=200, type=int, help="对抗噪声粘贴时的尺寸")
    parser.add_argument("--save_adv_size", default=1080, type=int, help="对抗噪声保存尺寸")

    # NeRF相关文件
    parser.add_argument("--transforms_path", default="../BananaScene/transforms.json", type=str, help="原始变换文件路径")
    parser.add_argument("--output_transforms_path", default="../BananaScene/short_transforms.json", type=str, help="输出变换文件路径")
    parser.add_argument("--input_saved_nerf_file_path", default="../SavedModel.msgpack", type=str, help="输入NeRF模型路径")
    parser.add_argument("--output_saved_nerf_file_path", default="../TestBanana.msgpack", type=str, help="输出NeRF模型路径")

    # 分类标签相关
    parser.add_argument("--true_class", default="banana", type=str, help="物体真实类别")
    parser.add_argument("--target_class", default="slug", type=str, help="对抗目标类别")
    parser.add_argument('-l', '--negative_labels', nargs='+', help='需要避免的负标签列表（如apple orange）')
    parser.add_argument("--num_imgs", default=20, type=int, help="观测空间图像数量")

    # PPO超参数
    parser.add_argument("--n_steps", default=2, type=int, help="PPO每步收集的样本数")
    parser.add_argument("--batch_size", default=2, type=int, help="PPO批处理大小")
    parser.add_argument("--max_grad_norm", default=0.00001, type=float, help="梯度裁剪阈值")
    parser.add_argument('--theta_0', default=100, type=int, help="奖励函数中目标置信度权重")
    parser.add_argument("--theta_1", default=-1, type=int, help="奖励函数中真实类别置信度权重")
    parser.add_argument("--theta_2", default=0.00005, type=float, help="奖励函数中MSE权重")

    main(parser)
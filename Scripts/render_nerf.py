import json
import numpy as np
from PIL import Image


def main():
    import argparse
    import pyngp as ngp
    import torch
    import os
    parser = argparse.ArgumentParser()
    # 所有参数名小写（与命令行传入一致）
    parser.add_argument("--input_snapshot", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--transforms_path", required=True)
    parser.add_argument("--num_imgs", type=int, required=True)
    parser.add_argument("--img_idx", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--gpu_id", required=True, type=str, help="Instant-NGP使用的GPU ID（如1对应cuda:1）")
    args = parser.parse_args()
    print(f"当前接收的--gpu_id参数值：{args.gpu_id}，类型：{type(args.gpu_id)}")
    # 初始化pyngp（启用FP16省显存）
    args.gpu_id = int(args.gpu_id)  
    if torch.cuda.device_count() < 2:
        raise RuntimeError(f"论文双GPU设计要求至少2块GPU，当前仅检测到{torch.cuda.device_count()}块GPU")
# 4. 检查是否使用GPU 1（符合双GPU分工：CLIP用0，NeRF用1）
    if args.gpu_id != 1:
        raise RuntimeError("论文双GPU设计要求Instant-NGP运行在GPU 1，需指定--gpu_id 1")
    torch.cuda.set_device(1)
    print(f"Instant-NGP 绑定 GPU {args.gpu_id}，当前可用 GPU 数量：{torch.cuda.device_count()}")
    print(f"GPU {args.gpu_id} 名称：{torch.cuda.get_device_name(args.gpu_id)}")
    print(f"Instant-NGP已绑定GPU {args.gpu_id}，符合论文双GPU分工要求")
    testbed = ngp.Testbed()
    testbed.load_snapshot(args.input_snapshot)

    # 读取transforms.json（变量名小写）
    with open(args.transforms_path, "r") as f:
        ref_transforms = json.load(f)
    frames = ref_transforms["frames"]

    # 校验img_idx有效性（变量名小写）
    if args.img_idx < 0 or args.img_idx >= len(frames):
        raise IndexError(f"img_idx {args.img_idx} 超出范围（共{len(frames)}张）")
    frame = frames[args.img_idx]

    # 计算相机FOV（变量名小写）
    camera_angle_x = None
    if "camera_angle_x" in ref_transforms:
        camera_angle_x = ref_transforms["camera_angle_x"]
    elif "fl_x" in ref_transforms and "w" in ref_transforms:
        camera_angle_x = 2 * np.arctan(ref_transforms["w"] / (2 * ref_transforms["fl_x"]))
    elif "frames" in ref_transforms and len(ref_transforms["frames"]) > 0:
        first_frame = ref_transforms["frames"][0]
        if "fl_x" in first_frame and "w" in first_frame:
            camera_angle_x = 2 * np.arctan(first_frame["w"] / (2 * first_frame["fl_x"]))
    if camera_angle_x is None:
        raise ValueError("未找到相机视场角参数（camera_angle_x或fl_x + w）")

    # 设置相机参数（变量名小写）
    testbed.fov_axis = 0
    testbed.fov = camera_angle_x * 180 / np.pi
    cam_matrix = frame["transform_matrix"]
    testbed.set_nerf_camera_matrix(np.matrix(cam_matrix)[:-1, :])

    # 渲染图像（使用命令行传入的宽高，变量名小写）
    image = testbed.render(args.width, args.height, 16, True)
    img_rgb = image[:, :, :3]  # 丢弃alpha通道
    img_np = (img_rgb * 255).clip(0, 255).astype(np.uint8)

    # 保存图像（文件名与step方法加载一致）
    os.makedirs(args.output_dir, exist_ok=True)
    img_name = f"img_{args.img_idx}.png"  # 与step方法中加载的文件名匹配
    img_path = os.path.join(args.output_dir, img_name)
    Image.fromarray(img_np).save(img_path)
    print(f"已保存渲染图像：{img_path}（尺寸：{args.width}x{args.height}）")

    # 清理显存（关键）
    del testbed
    torch.cuda.empty_cache()
    print(f"已释放第{args.img_idx}张图像的渲染显存")

if __name__ == "__main__":
    main()
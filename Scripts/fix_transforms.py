import json
import os

# 定义文件路径（替换为你的 short_transforms.json 路径）
transforms_path = "/home/hdda/txk/AdvIRL/data/Truck/short_transforms.json"

# 读取原始 JSON 数据
with open(transforms_path, "r") as f:
    data = json.load(f)

# 从第一个帧中提取 camera_angle_x（假设所有帧的该值一致）
if "frames" in data and len(data["frames"]) > 0:
    first_frame = data["frames"][0]
    if "camera_angle_x" in first_frame:
        # 将 camera_angle_x 添加到顶层
        data["camera_angle_x"] = first_frame["camera_angle_x"]
        print(f"已提取 camera_angle_x: {data['camera_angle_x']} 到顶层")
    else:
        raise ValueError("帧数据中未找到 camera_angle_x 字段")
else:
    raise ValueError("JSON 中未找到有效的 frames 字段")

# 保存修改后的 JSON
with open(transforms_path, "w") as f:
    # 保留缩进，确保格式美观
    json.dump(data, f, indent=2)

print(f"已成功修改 {transforms_path}")
import json
import os
from pathlib import Path

def clean_transforms_json(
    input_json_path: str,
    output_json_path: str,
    valid_image_suffixes: tuple = (".jpg", ".jpeg", ".png"),
    remove_path_prefix: bool = True  # 移除file_path中的路径前缀，仅保留文件名（论文21-40节要求）
) -> None:
    """
    基于论文21-25节、21-40节规范，清理transforms.json：
    1. 仅保留file_path为有效图像后缀的条目（排除非图像文件，如transforms.json自身）
    2. 规范file_path格式：移除路径前缀，仅保留文件名（确保与--input_image_folder拼接后有效）
    3. 新增image_extensions字段，明确有效图像后缀（贴合论文“数据筛选”隐含要求）
    """
    # 1. 加载原始transforms.json（论文要求配置文件需为标准JSON格式）
    try:
        with open(input_json_path, "r", encoding="utf-8") as f:
            transforms_data = json.load(f)
        print(f"✅ 成功加载原始配置文件：{input_json_path}")
    except FileNotFoundError:
        raise FileNotFoundError(f"❌ 原始配置文件不存在：{input_json_path}（参考论文21-40节“数据集路径规范”）")
    except json.JSONDecodeError:
        raise ValueError(f"❌ 原始配置文件JSON格式错误（参考论文21-40节“标准数据集配置要求”）")

    # 2. 验证frames字段是否存在（论文21-25节要求配置文件需含frames列表映射图像与相机参数）
    if "frames" not in transforms_data or not isinstance(transforms_data["frames"], list):
        raise KeyError(f"❌ 配置文件缺少frames字段或格式错误（参考论文21-25节“NeRF数据集核心结构”）")

    # 3. 清理frames：仅保留有效图像条目（论文21-25节“仅使用有效图像进行CLIP分类”要求）
    cleaned_frames = []
    invalid_entries = 0
    for idx, frame in enumerate(transforms_data["frames"]):
        # 3.1 跳过无file_path的条目
        if "file_path" not in frame:
            invalid_entries += 1
            continue
        
        # 3.2 提取file_path的文件名（移除前缀，如"images/0001.jpg"→"0001.jpg"，论文21-40节路径规范）
        file_path = frame["file_path"]
        if remove_path_prefix:
            file_name = os.path.basename(file_path)  # 核心：仅保留文件名
        else:
            file_name = file_path
        
        # 3.3 筛选有效图像后缀（排除非图像文件，论文21-25节“图像预处理筛选”要求）
        if file_name.lower().endswith(valid_image_suffixes):
            # 更新frame的file_path为规范格式
            frame["file_path"] = file_name
            cleaned_frames.append(frame)
            print(f"ℹ️  保留有效图像条目：{file_name}（索引：{idx}）")
        else:
            invalid_entries += 1
            print(f"ℹ️  移除非图像条目：{file_path}（索引：{idx}，后缀不匹配有效图像类型）")

    # 4. 验证清理后frames非空（论文21-40节要求数据集需含至少1张有效图像）
    if not cleaned_frames:
        raise ValueError(f"❌ 清理后无有效图像条目（参考论文21-40节“数据集需含有效图像”要求）")
    transforms_data["frames"] = cleaned_frames
    print(f"\n✅ 完成frames清理：保留{len(cleaned_frames)}个有效图像条目，移除{invalid_entries}个无效条目")

    # 5. 新增image_extensions字段（贴合论文“数据筛选”隐含要求，辅助代码识别有效图像）
    transforms_data["image_extensions"] = list(valid_image_suffixes)
    print(f"ℹ️  新增image_extensions字段：{transforms_data['image_extensions']}")

    # 6. 保存清理后的配置文件（论文要求配置文件需可被Instant-NGP与AdvIRL代码读取）
    try:
        # 确保输出目录存在
        output_dir = os.path.dirname(output_json_path)
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(transforms_data, f, indent=2, ensure_ascii=False)
        print(f"\n✅ 清理后的配置文件已保存至：{output_json_path}")
    except Exception as e:
        raise RuntimeError(f"❌ 保存配置文件失败：{str(e)}（参考论文21-40节“数据集可写权限要求”）")

    # 7. 输出修改总结（符合论文“实验可复现性”要求，便于验证）
    print("\n" + "="*50)
    print("📋 配置文件修改总结（基于论文21-25/21-40节规范）")
    print("="*50)
    print(f"原始frames条目数：{len(transforms_data['frames']) + invalid_entries}")
    print(f"清理后frames条目数：{len(transforms_data['frames'])}")
    print(f"有效图像后缀：{valid_image_suffixes}")
    print(f"file_path格式：仅保留文件名（如'0001.jpg'）")
    print(f"适用--input_image_folder：图像与配置文件在同一目录（如/home/.../fox/）")
    print("="*50)


# --------------------------
# 请根据你的实际路径修改以下参数
# --------------------------
if __name__ == "__main__":
    # 输入：原始transforms.json路径（需与你的实际路径一致）
    INPUT_TRANSFORMS_PATH = "/home/hdda/txk/AdvIRL/instant-ngp/data/nerf/fox/transforms.json"
    # 输出：清理后的transforms.json路径（建议覆盖原始文件或保存为新文件）
    OUTPUT_TRANSFORMS_PATH = "/home/hdda/txk/AdvIRL/instant-ngp/data/nerf/fox/transforms_cleaned.json"
    # 有效图像后缀（论文21-40节使用的数据集以.jpg为主，可根据实际补充）
    VALID_IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

    # 执行清理（严格遵循论文规范）
    clean_transforms_json(
        input_json_path=INPUT_TRANSFORMS_PATH,
        output_json_path=OUTPUT_TRANSFORMS_PATH,
        valid_image_suffixes=VALID_IMAGE_SUFFIXES,
        remove_path_prefix=True  # 强制移除路径前缀，确保file_path仅为文件名（论文21-40节要求）
    )
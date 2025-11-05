import os
import msgpack
import numpy as np

class NeRF_Model():
    def __init__(self, input_snapshot, output_snapshot, input_image_folder, transforms_path, output_image_folder):
        # 仅保留路径管理，渲染逻辑已移至外部脚本
        self.input_snapshot = input_snapshot          # 输入模型路径
        self.output_snapshot = output_snapshot        # 输出模型路径（若需保存修改）
        self.input_image_folder = input_image_folder  # 原始图像目录（可能无用，保留兼容）
        self.transforms_path = transforms_path        # transforms.json 路径
        self.output_image_folder = output_image_folder  # 渲染结果保存目录

    # 保留模型参数加载功能（若需要修改 NeRF 参数）
    def loadNeRFData(self):
        with open(self.input_snapshot, "rb") as f:
            data_loaded = msgpack.unpackb(f.read(), raw=False)
            if "snapshot" not in data_loaded or "params_binary" not in data_loaded["snapshot"]:
                raise ValueError("NeRF 数据加载失败，缺少必要的字段！")
            parameters = np.frombuffer(data_loaded["snapshot"]["params_binary"], dtype=np.float16).copy()
        return data_loaded, parameters

    # 保留模型参数保存功能（若需要保存修改后的参数）
    def SaveParameters(self, data_loaded, parameters):
        if parameters.dtype != np.float16:
            parameters = parameters.astype(np.float16)
        data_loaded['snapshot']['params_binary'] = parameters.tobytes()
        with open(self.output_snapshot, "wb") as f:
            f.write(msgpack.packb(data_loaded, use_bin_type=True))
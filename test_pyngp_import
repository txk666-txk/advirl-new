
import pyngp as ngp
import torch
import numpy as np

# 检验1：pyngp是否成功导入
print("✅ pyngp模块导入成功！")
print(f"pyngp版本相关信息：{dir(ngp)[:5]}...")  # 打印部分属性，确认模块可用

# 检验2：验证224x224分辨率是否能正常处理（初始化Testbed并尝试渲染）
try:
    # 初始化pyngp.Testbed（不加载大模型，仅检验基础功能）
    testbed = ngp.Testbed()
    print("✅ pyngp.Testbed初始化成功！")
    
    # 尝试渲染224x224尺寸的图像（无实际模型，仅验证参数是否被接受）
    width = 224
    height = 224
    # 用空输入模拟渲染（避免加载模型占用显存）
    dummy_image = testbed.render(width, height, 1, True)  # 1=采样数，True=抗锯齿
    print(f"✅ 224x224分辨率渲染参数有效！渲染输出形状：{dummy_image.shape}")
    
except Exception as e:
    print(f"❌ 检验失败：{str(e)}")
    # 额外打印CUDA状态，帮助排查GPU问题
    print(f"CUDA是否可用：{torch.cuda.is_available()}")
    print(f"当前可用GPU数量：{torch.cuda.device_count()}")


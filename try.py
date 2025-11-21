import torch

# 使用你命令行中提供的模型路径
MODEL_PATH = '/home/fengbichuan/Experiment/ISIC-2018/isic2018/baseline/CTO_stitch/fold_0/checkpoints/checkpoint_0.pth.tar'

try:
    print(f"--- 正在加载 Checkpoint 文件: {MODEL_PATH} ---")
    # 使用 map_location='cpu' 安全加载，防止GPU内存问题
    checkpoint = torch.load(MODEL_PATH, map_location='cpu')

    ## 1. 检查 Checkpoint 顶层 Key
    print("\n>>> 1. Checkpoint 顶层 Key (保存了什么信息):")
    top_level_keys = list(checkpoint.keys())
    print(top_level_keys)

    ## 2. 检查元数据 (Epoch, 性能等)
    print("\n>>> 2. 检查 Epoch 和其他元数据:")
    for key in top_level_keys:
        if key != 'state_dict':
            value = checkpoint[key]
            # 尝试打印前几个非字典或非列表的元数据
            if isinstance(value, (int, float, str)):
                print(f"  Key '{key}': {value}")
            elif isinstance(value, dict):
                print(f"  Key '{key}' is a dict (e.g., optimizer/config)")
            else:
                 print(f"  Key '{key}' found.")


    ## 3. 检查模型层级结构 (State Dict Keys)
    print("\n>>> 3. 检查模型层级结构 (State Dict Keys):")

    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
        state_dict_keys = list(state_dict.keys())
        
        print(f"  总共的权重 Key 数量: {len(state_dict_keys)}")
        
        # 只打印前 10 个 key 来确认模型结构
        print("  前 10 个 Key (用于确认层级名称):")
        for i, key in enumerate(state_dict_keys[:10]):
            print(f"    {i+1}. {key}")
            
        # 打印最后一个 key 及其形状
        if state_dict_keys:
            last_key = state_dict_keys[-1]
            print(f"\n  最后一个 Key: {last_key}")
            print(f"  形状 (Shape): {state_dict[last_key].shape}")
            
    else:
        print("!!! 警告: Checkpoint 中没有找到 'state_dict' Key，模型权重可能不在预期位置。!!!")

except Exception as e:
    print(f"\n!!! 错误: 无法加载 Checkpoint 文件，请检查路径和文件是否损坏。!!!")
    print(f"具体错误信息: {e}")
# Visualization for VMLSTM on Moving Car Dataset

## 使用方法

### 基本用法

```bash
python visualize_vmlstm_movingcar.py \
    --checkpoint path/to/checkpoint.pth \
    --idx 0 \
    --data_root ./data \
    --output_dir ./visualization/outputs
```

### 参数说明

- `--checkpoint`: 训练好的模型checkpoint路径（必需）
- `--idx`: 要可视化的数据集样本索引（默认：0）
- `--data_root`: 数据集根目录（默认：./data）
- `--output_dir`: 输出目录（默认：./visualization/outputs）
- `--device`: 使用的设备，cuda或cpu（默认：cuda）

### 输出文件

脚本会生成以下文件：
- `input_idx{idx}.png`: 输入帧可视化
- `true_idx{idx}.png`: 真实帧可视化
- `pred_idx{idx}.png`: 预测帧可视化
- `comparison_idx{idx}.gif`: 对比动画

## 示例

```bash
# 可视化测试集中的第5个样本
python visualize_vmlstm_movingcar.py \
    --checkpoint ./work_dirs/movingcar_vmlstm/checkpoint.pth \
    --idx 5
```

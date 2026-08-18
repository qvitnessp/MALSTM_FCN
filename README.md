# ALSTM-FCN-SE ECG 分类（PyTorch）

本项目使用 PyTorch 实现 Attention-LSTM、全卷积网络（FCN）与 Squeeze-and-Excitation（SE）相结合的时间序列分类模型，用于单次心搏的 ECG 二分类：

- `normal`：正常心搏
- `abnormal`：室上性早搏（SVPB）

## 项目结构

```text
ALSTM_FCN/
├── ecg/
│   ├── README             # ECG 数据集原始说明
│   ├── normal/            # 正常心搏
│   └── abnormal/          # 异常心搏
├── data.py                # 数据读取、补零、划分和 DataLoader
├── model.py               # ALSTM-FCN-SE 模型
├── train.py               # 训练与验证
├── predict.py             # 使用检查点预测 NumPy 数据
├── requirements.txt       # Python 依赖
└── README.md
```

## ECG 数据集

数据来自 MIT-BIH Supraventricular Arrhythmia Database 的 801 号记录。当前目录包含 200 个心搏：

| 类别 | 标签 | 样本数 |
| --- | ---: | ---: |
| `normal` | 0 | 133 |
| `abnormal` | 1 | 67 |
| 合计 |  | 200 |

每个心搏由三个同名文件组成。例如：

```text
801_000062.0     # 导联 0
801_000062.1     # 导联 1
801_000062.ann   # 标注信息
```

`.0` 和 `.1` 文件包含采样点编号与信号值。程序读取第二列信号值，将两个导联组合为一个样本；分类标签由样本所在的 `normal` 或 `abnormal` 目录决定。

### 数据预处理

原始心搏的时间长度不同，最长样本 `801_001404` 包含 152 个时间步。加载数据时：

1. 检查每个样本是否同时具有 `.0`、`.1` 和 `.ann` 文件；
2. 检查同一心搏两个导联的长度是否一致；
3. 分别对每个样本的每个导联进行均值为 0、标准差为 1 的标准化；
4. 在信号末尾补零至 152 个时间步，不改变原始采样值；
5. 生成形状为 `(样本数, 导联数, 时间步数)` 的 `float32` 数组。

当前数据最终形状为：

```text
X: (200, 2, 152)
y: (200,)
```

可以通过 `--target-length` 指定更长的补零长度，但不能小于数据中的最长原始信号，否则程序会报错。

### 训练集与验证集

未提供独立验证集时，程序默认使用随机种子 42 进行 50/50 分层划分。分层划分尽可能保持两个集合中的类别比例一致：

| 数据集 | normal | abnormal | 总数 |
| --- | ---: | ---: | ---: |
| 训练集 | 67 | 33 | 100 |
| 验证集 | 66 | 34 | 100 |

类别样本数为奇数，因此每个类别无法完全均分，但训练集和验证集的总样本数均为 100。相同的随机种子会产生相同的划分。

## 模型结构

模型接收 `(B, V, T)` 形状的数据。对于当前 ECG 数据，输入为 `(B, 2, 152)`。

```text
                         ┌─ Attention-LSTM ─ Dropout ─┐
输入 (B, 2, 152) ────────┤                            ├─ 拼接 ─ 全连接层 ─ logits
                         └─ 3 层 FCN + 2 个 SEBlock ──┘
```

- Attention-LSTM 分支输出 128 维特征；当前实现把导联作为序列位置，把每条完整波形作为该位置的特征。
- FCN 分支使用卷积核大小为 8、5、3 的三层一维卷积提取波形特征。
- 前两个卷积块使用 SE 通道注意力动态调整卷积通道权重。
- 两个分支各输出 128 维特征，拼接为 256 维后完成分类。
- 模型输出未经 Softmax 的 logits，训练时直接交给 `CrossEntropyLoss`。

## 环境安装

建议使用 Python 虚拟环境：

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

主要依赖：

- Python 3.10 或更高版本（代码使用 `str | Path` 类型语法）
- NumPy 1.24 或更高版本
- PyTorch 2.1 或更高版本

训练时会自动选择 CUDA；CUDA 不可用时使用 CPU。

## 使用 ECG 文件夹训练

使用默认配置训练：

```powershell
python train.py --ecg-dir ecg --epochs 100 --batch-size 32
```

常用参数：

```powershell
python train.py `
  --ecg-dir ecg `
  --epochs 100 `
  --batch-size 32 `
  --lr 0.001 `
  --val-ratio 0.5 `
  --seed 42 `
  --output checkpoints\best.pt
```

| 参数 | 默认值 | 说明 |
| --- | ---: | --- |
| `--ecg-dir` | 无 | 包含 `normal/` 和 `abnormal/` 的 ECG 根目录 |
| `--target-length` | 最长心搏 | 补零后的时间长度 |
| `--epochs` | 100 | 训练轮数 |
| `--batch-size` | 128 | 批次大小 |
| `--lr` | 0.001 | Adam 学习率 |
| `--val-ratio` | 0.5 | 验证集比例 |
| `--seed` | 42 | 随机种子 |
| `--output` | `checkpoints/best.pt` | 最佳检查点路径 |

每轮训练会输出训练损失、训练准确率、验证损失和验证准确率。验证准确率最高的模型保存在 `--output` 指定的位置，同时生成同名 JSON 摘要文件。

## 使用 NumPy 数组训练

项目仍支持 `.npy` 或只包含一个数组的 `.npz` 文件。特征形状必须为：

```text
(样本数, 变量数, 时间步数)
```

标签可以是一维类别标签，也可以是二维 one-hot 标签。

自动划分验证集：

```powershell
python train.py `
  --x-train data\X_train.npy `
  --y-train data\y_train.npy `
  --epochs 100
```

使用独立验证集：

```powershell
python train.py `
  --x-train data\X_train.npy `
  --y-train data\y_train.npy `
  --x-val data\X_val.npy `
  --y-val data\y_val.npy
```

## 预测

`predict.py` 接受已经预处理好的 `.npy` 或单数组 `.npz` 特征文件，其形状必须与检查点中保存的模型配置一致。例如当前 ECG 模型通常要求 `(N, 2, 152)`：

```powershell
python predict.py `
  --checkpoint checkpoints\best.pt `
  --x data\X_test.npy `
  --output predictions.npz
```

输出 `predictions.npz` 包含：

- `predictions`：预测类别名称；
- `probabilities`：每个样本属于各类别的概率。

注意：当前 `predict.py` 不会直接读取原始 ECG 目录。预测新 ECG 数据时，应使用与训练阶段相同的双导联配对、单信号标准化和末尾补零规则，先生成 NumPy 特征。

## 快速检查模型

安装依赖后，可以执行：

```powershell
python -c "import torch; from model import ALSTMFCN; m=ALSTMFCN(2,152,2); print(m(torch.randn(4,2,152)).shape)"
```

预期输出：

```text
torch.Size([4, 2])
```

## 注意事项

- 数据量只有 200 个样本，建议结合多次实验或交叉验证评估模型稳定性。
- 所有样本都来自 SVDB 的 801 号记录，因此当前结果不能直接代表跨患者泛化能力。
- `abnormal` 样本少于 `normal` 样本，评估时除准确率外还可关注精确率、召回率、F1 和混淆矩阵。
- 默认 LSTM Dropout 为 0.8，正则化较强，可根据验证结果调整。

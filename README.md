# Gibbs Sampling Experiment

这是一个基于 Python 3.12 实现的 Gibbs 采样实验项目，旨在演示 Gibbs 采样在二维分布（单峰及双峰）下的收敛性、可视化路径以及并行化加速。

## 运行环境
- **Python 版本**: 3.12
- **主要依赖**: `numpy`, `matplotlib`, `scipy`, `seaborn`

安装依赖：
```bash
pip install -r requirements.txt
```

## 项目结构
- `src/model.py`: 定义目标分布模型（二维正态分布 `BivariateGaussian` 和混合高斯双峰分布 `BimodalGaussian`）。
- `src/sampler.py`: 实现 Gibbs 采样算法，包括单链采样器 `GibbsSampler` 和基于多进程的并行采样器 `ParallelGibbsSampler`。
- `src/plotting.py`: 封装了实验所需的所有可视化函数（目标等高线、向量化路径图、KDE 密度图、差异热力图）。
- `main.py`: 实验的主入口脚本，支持通过命令行参数配置实验。
- `experiment.ipynb`: 交互式 Notebook，包含单/多线程对比及完整可视化流程。

## 使用方法

### 运行 main.py
你可以通过命令行运行不同的实验配置：

1. **单峰正态分布实验**：
   ```bash
   python main.py normal --samples 5000 --chains 1
   ```

2. **双峰混合分布实验（多链并行）**：
   ```bash
   python main.py bimodal --samples 20000 --chains 4
   ```

**命令行参数说明**：
- `type`: 必选。实验类型，可选 `normal` 或 `bimodal`。
- `--samples`: 采样数量（如果是多链，则为每条链的采样数）。
- `--burn_in`: 丢弃的初始样本数（Burn-in 阶段）。
- `--chains`: 并行链数。若大于 1，则启动多进程并行采样。

### 运行交互式实验
启动 Jupyter Notebook 并打开 `experiment.ipynb`：
```bash
jupyter notebook experiment.ipynb
```

## 实验产出
运行脚本后，将自动：
1. 输出数值评估结果（均值误差、协方差误差、耗时等）。
2. 保存并显示可视化图表（`.png` 格式），包括采样路径的向量化展示及与理论分布的对比。

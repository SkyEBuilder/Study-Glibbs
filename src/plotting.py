import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import kde

def plot_target_contour(model, ax, x_range=(-3, 3), y_range=(-3, 3), title="Target Distribution"):
    """绘制目标分布的等高线图"""
    x = np.linspace(x_range[0], x_range[1], 100)
    y = np.linspace(y_range[0], y_range[1], 100)
    X, Y = np.meshgrid(x, y)
    pos = np.dstack((X, Y))
    Z = model.pdf(pos)
    
    ax.contour(X, Y, Z, levels=10, cmap='viridis')
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    return X, Y, Z

def plot_sampling_path(history, ax, num_steps=50, title="Gibbs Sampling Path (with Vectors)"):
    """绘制采样路径（前 N 步），使用向量（箭头）和颜色渐变表示更新过程"""
    path = history[:num_steps*2] # 每步更新包含两个子步骤 (x1_new, x2_old) 和 (x1_new, x2_new)
    n_points = len(path)
    
    # 颜色映射
    colors = plt.cm.cool(np.linspace(0, 1, n_points))
    
    # 使用 quiver 绘制向量箭头
    # X, Y 为起始点坐标
    # U, V 为向量分量
    X = path[:-1, 0]
    Y = path[:-1, 1]
    U = path[1:, 0] - X
    V = path[1:, 1] - Y
    
    # 为了让箭头更清晰，我们分步绘制或调整 quiver 参数
    q = ax.quiver(X, Y, U, V, color=colors[:-1], angles='xy', scale_units='xy', scale=1, 
                  width=0.005, headwidth=3, headlength=4, alpha=0.8)
    
    # 标记起点和终点
    ax.plot(path[0, 0], path[0, 1], 'ro', markersize=8, label='Start')
    ax.plot(path[-1, 0], path[-1, 1], 'gx', markersize=10, markeredgewidth=3, label='End')
    
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend()

def plot_generated_contour(samples, ax, x_range=(-3, 3), y_range=(-3, 3), title="Generated Samples KDE"):
    """绘制生成样本的核密度估计等高线图"""
    x = samples[:, 0]
    y = samples[:, 1]
    
    # 使用 seaborn 绘制 KDE
    sns.kdeplot(x=x, y=y, ax=ax, cmap="magma", fill=True, thresh=0.05, levels=10)
    ax.set_xlim(x_range)
    ax.set_ylim(y_range)
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")

def plot_difference_heatmap(X, Y, Z_target, samples, ax, title="Difference (Target - Predicted)"):
    """绘制目标分布与采样分布之间的差异图"""
    # 估计生成样本的密度
    k = kde.gaussian_kde(samples.T)
    pos = np.vstack([X.ravel(), Y.ravel()])
    Z_pred = k(pos).reshape(X.shape)
    
    # 归一化以方便比较（密度函数本身是归一化的，但 KDE 可能有微小偏差）
    Z_diff = Z_target - Z_pred
    
    im = ax.pcolormesh(X, Y, Z_diff, cmap='RdBu_r', shading='auto')
    plt.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")

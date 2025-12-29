import numpy as np
import matplotlib.pyplot as plt
import argparse
import time
from src.model import BivariateGaussian, BimodalGaussian
from src.sampler import GibbsSampler, ParallelGibbsSampler
from src.plotting import (
    plot_target_contour, 
    plot_sampling_path, 
    plot_generated_contour, 
    plot_difference_heatmap
)

def evaluate_sampling(samples, model, duration):
    """
    通过数值计算评估采样效果。
    """
    sample_mean = np.mean(samples, axis=0)
    sample_cov = np.cov(samples.T)
    
    print("\n--- 数值评估结果 ---")
    print(f"耗时: {duration:.4f} 秒")
    print(f"总样本数: {len(samples)}")
    print(f"理论均值: {model.mean}")
    print(f"采样均值: {sample_mean}")
    print(f"理论协方差:\n{model.cov}")
    print(f"采样协方差:\n{sample_cov}")
    
    # 均方误差 (MSE)
    mean_error = np.linalg.norm(sample_mean - model.mean)
    cov_error = np.linalg.norm(sample_cov - model.cov)
    print(f"均值误差 (L2): {mean_error:.6f}")
    print(f"协方差误差 (Frobenius): {cov_error:.6f}")

def main():
    parser = argparse.ArgumentParser(description="Gibbs Sampling Experiment")
    parser.add_argument("type", choices=["normal", "bimodal"], help="Experiment type")
    parser.add_argument("--samples", type=int, default=5000, help="Samples per chain")
    parser.add_argument("--burn_in", type=int, default=500, help="Burn-in per chain")
    parser.add_argument("--chains", type=int, default=1, help="Number of parallel chains")
    args = parser.parse_args()

    # 1. 初始化模型
    if args.type == "normal":
        mean = [0, 0]
        cov = [[1, 0.8], [0.8, 1]]
        model = BivariateGaussian(mean, cov)
        x_range, y_range = (-4, 4), (-4, 4)
        initial_state = [0.0, 0.0]
    else: # bimodal
        means = [np.array([-2.5, -2.5]), np.array([2.5, 2.5])]
        covs = [np.array([[0.5, 0.3], [0.3, 0.5]]), np.array([[0.5, -0.3], [-0.3, 0.5]])]
        weights = [0.5, 0.5]
        model = BimodalGaussian(means, covs, weights)
        x_range, y_range = (-6, 6), (-6, 6)
        initial_state = [-2.0, -2.0]
    
    # 2. 执行采样
    start_time = time.time()
    if args.chains > 1:
        print(f"启动并行采样 ({args.chains} 条链)...")
        sampler = ParallelGibbsSampler(model, n_chains=args.chains)
        samples, histories = sampler.sample(num_samples_per_chain=args.samples, burn_in=args.burn_in)
    else:
        print("启动单链采样...")
        sampler = GibbsSampler(model)
        samples, history = sampler.sample(num_samples=args.samples, initial_state=initial_state, burn_in=args.burn_in)
        histories = [history] # 包装成列表统一处理
    duration = time.time() - start_time
    
    # 3. 数值评估
    evaluate_sampling(samples, model, duration)
    
    # 4. 可视化
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle(f"Gibbs Sampling: {args.type.capitalize()} ({args.chains} chains)", fontsize=16)
    
    # 图 1: 目标分布等高线
    X, Y, Z_target = plot_target_contour(model, axes[0, 0], x_range=x_range, y_range=y_range)
    
    # 图 2: 采样路径 (如果是多链，展示每条链的前 50 步)
    for i, h in enumerate(histories):
        label = f"Chain {i+1}" if args.chains > 1 else "Path"
        plot_sampling_path(h, axes[0, 1], num_steps=50, title=f"Paths ({len(histories)} chains)")
    
    # 图 3: 生成样本的密度估计
    plot_generated_contour(samples, axes[1, 0], x_range=x_range, y_range=y_range)
    
    # 图 4: 差异图
    plot_difference_heatmap(X, Y, Z_target, samples, axes[1, 1])
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    filename = f"gibbs_results_{args.type}_c{args.chains}.png"
    plt.savefig(filename)
    print(f"\n结果已保存至 {filename}")
    plt.show()

if __name__ == "__main__":
    main()

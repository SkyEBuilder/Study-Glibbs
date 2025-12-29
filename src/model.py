import numpy as np
from scipy.stats import multivariate_normal

class BivariateGaussian:
    """
    二维正态分布模型，支持联合分布密度计算和条件分布采样。
    """
    def __init__(self, mean=None, cov=None):
        if mean is None:
            mean = np.array([0, 0])
        if cov is None:
            cov = np.array([[1, 0.8], [0.8, 1]])
        
        self.mean = np.array(mean)
        self.cov = np.array(cov)
        self.rv = multivariate_normal(self.mean, self.cov)
        
        # 计算条件分布所需的参数
        self.mu1, self.mu2 = self.mean
        self.sigma1_sq = self.cov[0, 0]
        self.sigma2_sq = self.cov[1, 1]
        self.sigma1 = np.sqrt(self.sigma1_sq)
        self.sigma2 = np.sqrt(self.sigma2_sq)
        self.rho = self.cov[0, 1] / (self.sigma1 * self.sigma2)
        
        self.cond_sigma1 = np.sqrt((1 - self.rho**2) * self.sigma1_sq)
        self.cond_sigma2 = np.sqrt((1 - self.rho**2) * self.sigma2_sq)

    def pdf(self, pos):
        """计算联合分布的概率密度"""
        return self.rv.pdf(pos)

    def sample_x1_given_x2(self, x2):
        """从 p(x1 | x2) 中采样"""
        mu_cond = self.mu1 + self.rho * (self.sigma1 / self.sigma2) * (x2 - self.mu2)
        return np.random.normal(mu_cond, self.cond_sigma1)

    def sample_x2_given_x1(self, x1):
        """从 p(x2 | x1) 中采样"""
        mu_cond = self.mu2 + self.rho * (self.sigma2 / self.sigma1) * (x1 - self.mu1)
        return np.random.normal(mu_cond, self.cond_sigma2)

class BimodalGaussian:
    """
    双峰分布模型（混合高斯分布），由两个二维正态分布组成。
    p(x) = w1 * N(x; mu1, cov1) + w2 * N(x; mu2, cov2)
    """
    def __init__(self, means=None, covs=None, weights=None):
        if means is None:
            means = [np.array([-2, -2]), np.array([2, 2])]
        if covs is None:
            covs = [np.eye(2), np.eye(2)]
        if weights is None:
            weights = [0.5, 0.5]
            
        self.components = [BivariateGaussian(m, c) for m, c in zip(means, covs)]
        self.weights = np.array(weights)
        self.mean = np.sum([w * m for w, m in zip(self.weights, means)], axis=0)
        
        # 计算混合分布的协方差: Cov = sum(wi * (Covi + mui*mui^T)) - mu*mu^T
        term1 = np.zeros((2, 2))
        for w, m, c in zip(self.weights, means, covs):
            term1 += w * (c + np.outer(m, m))
        self.cov = term1 - np.outer(self.mean, self.mean)

    def pdf(self, pos):
        """计算混合分布的概率密度"""
        probs = [w * comp.pdf(pos) for w, comp in zip(self.weights, self.components)]
        return np.sum(probs, axis=0)

    def _sample_cond(self, given_val, dim):
        """
        混合高斯的条件分布采样。
        p(x1 | x2) = sum( w_i(x2) * p_i(x1 | x2) )
        其中 w_i(x2) = w_i * p_i(x2) / p(x2)
        """
        # 1. 计算每个组件在给定值处的边缘密度 p_i(x_given)
        if dim == 0: # 给定 x2, 采 x1
            comp_marginal_densities = [multivariate_normal(c.mean[1], c.cov[1,1]).pdf(given_val) 
                                       for c in self.components]
        else: # 给定 x1, 采 x2
            comp_marginal_densities = [multivariate_normal(c.mean[0], c.cov[0,0]).pdf(given_val) 
                                       for c in self.components]
        
        # 2. 计算混合权重 w_i(given_val)
        weighted_densities = self.weights * comp_marginal_densities
        norm_weights = weighted_densities / np.sum(weighted_densities)
        
        # 3. 随机选择一个组件
        comp_idx = np.random.choice(len(self.components), p=norm_weights)
        
        # 4. 从选定组件的条件分布中采样
        if dim == 0:
            return self.components[comp_idx].sample_x1_given_x2(given_val)
        else:
            return self.components[comp_idx].sample_x2_given_x1(given_val)

    def sample_x1_given_x2(self, x2):
        return self._sample_cond(x2, 0)

    def sample_x2_given_x1(self, x1):
        return self._sample_cond(x1, 1)

import numpy as np
import multiprocessing as mp

class GibbsSampler:
    """
    Gibbs 采样器类。
    """
    def __init__(self, model):
        self.model = model

    def _run_chain(self, num_samples, initial_state=None, burn_in=100):
        """运行单条采样链（内部方法，便于多进程调用）"""
        if initial_state is None:
            x1, x2 = 0.0, 0.0
        else:
            x1, x2 = initial_state

        history = []
        history.append([x1, x2])

        for _ in range(num_samples):
            x1 = self.model.sample_x1_given_x2(x2)
            history.append([x1, x2])
            x2 = self.model.sample_x2_given_x1(x1)
            history.append([x1, x2])

        full_history = np.array(history)
        samples = full_history[1::2]
        
        if burn_in < len(samples):
            samples = samples[burn_in:]
            
        return samples, full_history

    def sample(self, num_samples, initial_state=None, burn_in=100):
        """执行单链 Gibbs 采样"""
        return self._run_chain(num_samples, initial_state, burn_in)

class ParallelGibbsSampler(GibbsSampler):
    """
    并行 Gibbs 采样器，通过多进程运行多条独立的采样链。
    """
    def __init__(self, model, n_chains=4):
        super().__init__(model)
        self.n_chains = n_chains

    def sample(self, num_samples_per_chain, burn_in=100):
        """
        并行采样。
        每个进程运行一条链，起始点随机。
        """
        # 为每条链生成不同的随机初始状态
        initial_states = [np.random.uniform(-3, 3, size=2) for _ in range(self.n_chains)]
        
        # 使用进程池并行执行
        with mp.Pool(processes=self.n_chains) as pool:
            results = pool.starmap(self._run_chain, 
                                  [(num_samples_per_chain, istate, burn_in) for istate in initial_states])
        
        # 合并所有链的结果
        all_samples = np.vstack([res[0] for res in results])
        all_histories = [res[1] for res in results] # 保留多条路径历史
        
        return all_samples, all_histories

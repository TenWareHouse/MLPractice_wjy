"""
支持向量机 (SVM) 实现
使用SMO算法求解凸二次规划问题
"""
import numpy as np


class CustomSVM:
    """自定义支持向量机实现"""
    
    def __init__(self, C=1.0, kernel='rbf', gamma='scale', max_iter=1000):
        """
        初始化SVM模型
        
        参数:
            C: 正则化参数
            kernel: 核函数 ('linear', 'rbf', 'poly')
            gamma: RBF核函数的参数
            max_iter: 最大迭代次数
        """
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.max_iter = max_iter
        self.support_vectors_ = None
        self.support_vector_labels_ = None
        self.dual_coef_ = None
        self.intercept_ = 0
        self.X_train = None
        self.y_train = None
    
    def _linear_kernel(self, X1, X2):
        """线性核"""
        return np.dot(X1, X2.T)
    
    def _rbf_kernel(self, X1, X2):
        """RBF（径向基）核"""
        if self.gamma == 'scale':
            gamma = 1.0 / (X1.shape[1] * X1.var())
        else:
            gamma = self.gamma
        
        # ||x1 - x2||^2
        squared_dist = np.sum(X1 ** 2, axis=1).reshape(-1, 1) + \
                      np.sum(X2 ** 2, axis=1) - \
                      2 * np.dot(X1, X2.T)
        
        return np.exp(-gamma * squared_dist)
    
    def _polynomial_kernel(self, X1, X2, degree=3):
        """多项式核"""
        return (np.dot(X1, X2.T) + 1) ** degree
    
    def _kernel_function(self, X1, X2):
        """选择核函数"""
        if self.kernel == 'linear':
            return self._linear_kernel(X1, X2)
        elif self.kernel == 'rbf':
            return self._rbf_kernel(X1, X2)
        elif self.kernel == 'poly':
            return self._polynomial_kernel(X1, X2)
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")
    
    def _smo_algorithm(self):
        """简化的SMO算法"""
        n_samples = len(self.y_train)
        
        # 初始化拉格朗日乘子
        alphas = np.zeros(n_samples)
        
        # 计算核矩阵
        K = self._kernel_function(self.X_train, self.X_train)
        
        # 简化的迭代优化
        for iteration in range(self.max_iter):
            changed = False
            
            for i in range(n_samples):
                # 计算预测值和误差
                E_i = np.sum(alphas * self.y_train * K[:, i]) + self.intercept_ - self.y_train[i]
                
                # 检查KKT条件
                if (self.y_train[i] * E_i < -1e-3 and alphas[i] < self.C) or \
                   (self.y_train[i] * E_i > 1e-3 and alphas[i] > 0):
                    
                    # 随机选择第二个乘子
                    j = np.random.choice([idx for idx in range(n_samples) if idx != i])
                    
                    E_j = np.sum(alphas * self.y_train * K[:, j]) + self.intercept_ - self.y_train[j]
                    
                    # 计算边界
                    L = max(0, alphas[j] - alphas[i] if self.y_train[i] != self.y_train[j] else alphas[j] + alphas[i] - self.C)
                    H = min(self.C, alphas[j] + alphas[i] if self.y_train[i] == self.y_train[j] else alphas[j] - alphas[i] + self.C)
                    
                    if L == H:
                        continue
                    
                    # 更新乘子
                    eta = K[i, i] + K[j, j] - 2 * K[i, j]
                    if eta > 0:
                        alphas[j] += self.y_train[j] * (E_i - E_j) / eta
                        alphas[j] = np.clip(alphas[j], L, H)
                        
                        if abs(alphas[j] - alphas[j]) < 1e-8:
                            continue
                        
                        alphas[i] += self.y_train[i] * self.y_train[j] * (alphas[j] - alphas[j])
                        
                        # 更新截距
                        b1 = self.intercept_ - E_i - self.y_train[i] * (alphas[i] - alphas[i]) * K[i, i] - self.y_train[j] * (alphas[j] - alphas[j]) * K[i, j]
                        b2 = self.intercept_ - E_j - self.y_train[i] * (alphas[i] - alphas[i]) * K[i, j] - self.y_train[j] * (alphas[j] - alphas[j]) * K[j, j]
                        
                        if 0 < alphas[i] < self.C:
                            self.intercept_ = b1
                        elif 0 < alphas[j] < self.C:
                            self.intercept_ = b2
                        else:
                            self.intercept_ = (b1 + b2) / 2
                        
                        changed = True
            
            if not changed:
                break
        
        return alphas
    
    def fit(self, X, y):
        """训练模型"""
        # 转换为二分类标签
        unique_labels = np.unique(y)
        if len(unique_labels) > 2:
            # 多分类：使用OVR策略，暂时只处理第一个类别
            y = (y == unique_labels[0]).astype(float)
            y = 2 * y - 1  # 转换为-1和1
        else:
            y = 2 * (y == unique_labels[1]).astype(float) - 1  # 转换为-1和1
        
        self.X_train = X
        self.y_train = y
        
        # 使用SMO算法求解
        alphas = self._smo_algorithm()
        
        # 提取支持向量
        support_vector_indices = np.where(alphas > 1e-5)[0]
        
        self.support_vectors_ = self.X_train[support_vector_indices]
        self.support_vector_labels_ = self.y_train[support_vector_indices]
        self.dual_coef_ = alphas[support_vector_indices] * self.y_train[support_vector_indices]
    
    def decision_function(self, X):
        """计算决策函数值"""
        K = self._kernel_function(X, self.support_vectors_)
        return np.dot(K, self.dual_coef_) + self.intercept_
    
    def predict(self, X):
        """预测类别"""
        return np.sign(self.decision_function(X))
    
    def predict_proba(self, X):
        """预测概率"""
        decision = self.decision_function(X)
        # 使用sigmoid将决策值转换为概率
        prob = 1 / (1 + np.exp(-decision))
        return np.column_stack([1 - prob, prob])
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'C': self.C,
            'kernel': self.kernel,
            'gamma': self.gamma,
            'max_iter': self.max_iter
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


class CustomSVC(CustomSVM):
    """支持向量分类器"""
    pass


class CustomSVR(CustomSVM):
    """支持向量回归器"""
    
    def fit(self, X, y):
        """训练回归模型"""
        self.X_train = X
        self.y_train = y
        
        # 使用简化的SMO算法进行回归
        alphas = self._smo_regression()
        
        # 提取支持向量
        support_vector_indices = np.where(np.abs(alphas) > 1e-5)[0]
        
        self.support_vectors_ = self.X_train[support_vector_indices]
        self.support_vector_labels_ = self.y_train[support_vector_indices]
        self.dual_coef_ = alphas[support_vector_indices]
    
    def _smo_regression(self):
        """SMO算法用于回归"""
        n_samples = len(self.y_train)
        
        # 初始化拉格朗日乘子
        alphas = np.zeros(n_samples)
        
        # 计算核矩阵
        K = self._kernel_function(self.X_train, self.X_train)
        
        # 简化的迭代优化
        for iteration in range(self.max_iter):
            changed = False
            
            for i in range(n_samples):
                # 计算预测值和误差
                pred_i = np.sum(alphas * K[:, i]) + self.intercept_
                E_i = self.y_train[i] - pred_i
                
                # 检查是否需要更新
                # 对于回归，使用epsilon-tube
                eps = 0.1  # epsilon参数
                
                # 简化的更新条件
                if abs(E_i) > eps:
                    # 随机选择第二个乘子
                    j = np.random.choice([idx for idx in range(n_samples) if idx != i])
                    
                    pred_j = np.sum(alphas * K[:, j]) + self.intercept_
                    E_j = self.y_train[j] - pred_j
                    
                    # 更新乘子（简化版）
                    eta = K[i, i] + K[j, j] - 2 * K[i, j]
                    if eta > 1e-10:
                        alpha_i_new = alphas[i] + E_i / eta
                        alpha_j_new = alphas[j] - E_j / eta
                        
                        # 裁剪到[0, C]
                        alphas[i] = np.clip(alpha_i_new, 0, self.C)
                        alphas[j] = np.clip(alpha_j_new, 0, self.C)
                        
                        # 更新截距
                        if 0 < alphas[i] < self.C:
                            self.intercept_ = self.y_train[i] - np.sum(alphas * K[:, i])
                        elif 0 < alphas[j] < self.C:
                            self.intercept_ = self.y_train[j] - np.sum(alphas * K[:, j])
                        else:
                            self.intercept_ = (self.y_train[i] + self.y_train[j]) / 2 - \
                                             np.sum(alphas * (K[:, i] + K[:, j])) / 2
                        
                        changed = True
            
            if not changed and iteration > 10:
                break
        
        return alphas
    
    def decision_function(self, X):
        """计算回归函数值"""
        if self.support_vectors_ is None:
            return np.zeros(X.shape[0])
        K = self._kernel_function(X, self.support_vectors_)
        return np.dot(K, self.dual_coef_) + self.intercept_
    
    def predict(self, X):
        """预测连续值"""
        return self.decision_function(X)


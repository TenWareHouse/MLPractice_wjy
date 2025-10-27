"""
线性回归 (Linear Regression) 实现
使用最小二乘法（正规方程）或梯度下降
"""
import numpy as np


class CustomLinearRegression:
    """自定义线性回归实现"""
    
    def __init__(self, fit_intercept=True, method='normal'):
        """
        初始化线性回归模型
        
        参数:
            fit_intercept: 是否计算截距
            method: 求解方法 ('normal' 正规方程 或 'gradient' 梯度下降)
        """
        self.fit_intercept = fit_intercept
        self.method = method
        self.weights = None
        self.bias = None
        
        # 梯度下降参数
        self.learning_rate = 0.01
        self.max_iter = 1000
    
    def _add_intercept(self, X):
        """添加截距项"""
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)
    
    def fit(self, X, y):
        """
        训练模型
        
        参数:
            X: 特征矩阵 (n_samples, n_features)
            y: 目标值 (n_samples,)
        """
        if self.method == 'normal':
            # 正规方程法
            if self.fit_intercept:
                X = self._add_intercept(X)
            
            # 正规方程: w = (X^T * X)^(-1) * X^T * y
            self.weights = np.linalg.solve(np.dot(X.T, X), np.dot(X.T, y))
            
            if self.fit_intercept:
                self.bias = self.weights[0]
                self.weights = self.weights[1:]
        else:
            # 梯度下降法
            n_samples, n_features = X.shape
            self.weights = np.random.randn(n_features)
            self.bias = 0
            
            for i in range(self.max_iter):
                # 前向传播
                y_pred = np.dot(X, self.weights) + self.bias
                
                # 计算损失 (MSE)
                loss = np.mean((y_pred - y) ** 2)
                
                # 计算梯度
                dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
                db = (1 / n_samples) * np.sum(y_pred - y)
                
                # 更新参数
                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db
    
    def predict(self, X):
        """预测"""
        return np.dot(X, self.weights) + (self.bias if self.fit_intercept else 0)
    
    def score(self, X, y):
        """计算R²分数"""
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - (ss_res / ss_tot)
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'fit_intercept': self.fit_intercept,
            'method': self.method
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


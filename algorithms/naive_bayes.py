"""
朴素贝叶斯 (Naive Bayes) 实现
使用高斯分布假设
"""
import numpy as np
from scipy.stats import norm


class CustomGaussianNB:
    """自定义高斯朴素贝叶斯实现"""
    
    def __init__(self):
        """初始化模型"""
        self.classes_ = None
        self.class_prior_ = None
        self.means_ = None
        self.variances_ = None
    
    def fit(self, X, y):
        """
        训练模型
        
        参数:
            X: 特征矩阵 (n_samples, n_features)
            y: 标签 (n_samples,)
        """
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        n_features = X.shape[1]
        
        # 初始化
        self.means_ = np.zeros((n_classes, n_features))
        self.variances_ = np.zeros((n_classes, n_features))
        self.class_prior_ = np.zeros(n_classes)
        
        # 对每个类别计算均值和方差
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            
            # 计算先验概率
            self.class_prior_[i] = len(X_c) / len(X)
            
            # 计算均值和方差
            self.means_[i] = np.mean(X_c, axis=0)
            self.variances_[i] = np.var(X_c, axis=0)
            
            # 避免方差为0
            self.variances_[i] = np.maximum(self.variances_[i], 1e-9)
    
    def _predict_proba(self, X):
        """计算每个类别的概率"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        probabilities = np.zeros((n_samples, n_classes))
        
        for i, c in enumerate(self.classes_):
            # 计算高斯概率密度
            means = self.means_[i]
            variances = self.variances_[i]
            
            # log概率避免下溢出
            log_prob = -0.5 * np.sum(np.log(2 * np.pi * variances))
            log_prob -= 0.5 * np.sum(((X - means) ** 2) / variances, axis=1)
            log_prob += np.log(self.class_prior_[i])
            
            probabilities[:, i] = log_prob
        
        # 归一化概率
        probabilities = np.exp(probabilities - np.max(probabilities, axis=1, keepdims=True))
        probabilities /= np.sum(probabilities, axis=1, keepdims=True)
        
        return probabilities
    
    def predict_proba(self, X):
        """预测概率"""
        return self._predict_proba(X)
    
    def predict(self, X):
        """预测类别"""
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {}
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        return self


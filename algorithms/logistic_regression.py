"""
逻辑回归 (Logistic Regression) 实现
使用梯度下降法训练模型
"""
import numpy as np


class CustomLogisticRegression:
    """自定义逻辑回归实现"""
    
    def __init__(self, learning_rate=0.01, max_iter=1000, C=1.0):
        """
        初始化逻辑回归模型
        
        参数:
            learning_rate: 学习率
            max_iter: 最大迭代次数
            C: 正则化参数（越大表示正则化越弱）
        """
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.C = C
        self.weights = None
        self.bias = None
        self.losses = []
    
    def _sigmoid(self, z):
        """Sigmoid激活函数"""
        # 避免溢出
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def _loss(self, y_true, y_pred):
        """计算交叉熵损失"""
        # 避免log(0)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        loss = -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        # 添加L2正则化
        if self.C > 0:
            loss += np.sum(self.weights ** 2) / (2 * self.C)
        return loss
    
    def fit(self, X, y):
        """
        训练模型
        
        参数:
            X: 特征矩阵 (n_samples, n_features)
            y: 标签 (n_samples,)
        """
        n_samples, n_features = X.shape
        
        # 初始化参数
        self.weights = np.zeros(n_features)
        self.bias = 0
        
        # 梯度下降
        for i in range(self.max_iter):
            # 前向传播
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self._sigmoid(linear_model)
            
            # 计算损失
            loss = self._loss(y, y_pred)
            self.losses.append(loss)
            
            # 计算梯度
            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y)) + (self.weights / self.C if self.C > 0 else 0)
            db = (1 / n_samples) * np.sum(y_pred - y)
            
            # 更新参数
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db
            
            # 检查收敛
            if i > 0 and abs(self.losses[-2] - self.losses[-1]) < 1e-6:
                break
    
    def predict_proba(self, X):
        """预测概率"""
        linear_model = np.dot(X, self.weights) + self.bias
        return self._sigmoid(linear_model)
    
    def predict(self, X):
        """预测类别"""
        probabilities = self.predict_proba(X)
        return (probabilities >= 0.5).astype(int)
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'learning_rate': self.learning_rate,
            'max_iter': self.max_iter,
            'C': self.C
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


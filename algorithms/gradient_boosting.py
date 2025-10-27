"""
梯度提升 (Gradient Boosting) 实现
顺序训练多棵树，每棵树拟合前一棵树的残差
"""
import numpy as np
from algorithms.decision_tree import CustomDecisionTree


class CustomGradientBoosting:
    """自定义梯度提升实现"""
    
    def __init__(self, n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_split=2):
        """
        初始化梯度提升模型
        
        参数:
            n_estimators: 树的数量
            learning_rate: 学习率（收缩系数）
            max_depth: 每棵树的最大深度
            min_samples_split: 分裂所需最小样本数
        """
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.trees = []
        self.initial_prediction = None
        self.is_classification = True
    
    def _residual(self, y, y_pred):
        """计算残差"""
        if self.is_classification:
            # 分类：使用逻辑回归的残差
            return y - self._sigmoid(y_pred)
        else:
            # 回归：直接计算
            return y - y_pred
    
    def _sigmoid(self, x):
        """Sigmoid函数"""
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def fit(self, X, y):
        """训练模型"""
        # 判断是分类还是回归
        if len(np.unique(y)) < 20:  # 类别数少，认为是分类
            self.is_classification = True
            self.n_classes = len(np.unique(y))
            self.classes_ = np.unique(y)
        else:  # 连续值，认为是回归
            self.is_classification = False
            self.n_classes = 1
        
        # 初始化预测
        if self.is_classification:
            # 多分类时，初始化为0（相当于各类别概率均等）
            if self.n_classes > 2:
                # 多分类：初始化为0，简化处理
                self.initial_prediction = 0.0
            else:
                # 二分类：使用逻辑回归初始化
                mean_y = np.mean(y)
                # 防止除0或log(0)
                if mean_y < 1e-10:
                    mean_y = 1e-10
                elif mean_y > 1 - 1e-10:
                    mean_y = 1 - 1e-10
                self.initial_prediction = np.log(mean_y / (1 - mean_y))
        else:
            self.initial_prediction = np.mean(y)
        
        # 当前预测值
        predictions = np.full_like(y, self.initial_prediction, dtype=float)
        
        self.trees = []
        
        for i in range(self.n_estimators):
            # 计算残差
            residuals = self._residual(y, predictions)
            
            # 训练新树拟合残差
            tree = CustomDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            tree.fit(X, residuals)
            
            # 更新预测
            tree_pred = tree.predict(X)
            predictions += self.learning_rate * tree_pred
            
            self.trees.append(tree)
    
    def predict(self, X):
        """预测"""
        predictions = np.full((X.shape[0],), self.initial_prediction)
        
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
        
        if self.is_classification:
            # 分类预测
            if self.n_classes > 2:
                # 多分类：返回最接近的类别索引
                # 将predictions映射到类别
                # 简化处理：根据预测值的符号或范围决定类别
                pred_indices = np.clip(np.round(predictions), 0, self.n_classes - 1).astype(int)
                return self.classes_[pred_indices]
            else:
                # 二分类：使用阈值0.5
                return (self._sigmoid(predictions) >= 0.5).astype(int)
        else:
            # 回归：直接返回
            return predictions
    
    def predict_proba(self, X):
        """预测概率（仅分类）"""
        if not self.is_classification:
            raise ValueError("predict_proba only available for classification")
        
        predictions = np.full((X.shape[0],), self.initial_prediction)
        
        for tree in self.trees:
            predictions += self.learning_rate * tree.predict(X)
        
        prob = self._sigmoid(predictions)
        return np.column_stack([1 - prob, prob])
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'n_estimators': self.n_estimators,
            'learning_rate': self.learning_rate,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


class CustomGradientBoostingClassifier(CustomGradientBoosting):
    """分类梯度提升"""
    pass


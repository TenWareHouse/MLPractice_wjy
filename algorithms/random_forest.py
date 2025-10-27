"""
随机森林 (Random Forest) 实现
集成多棵决策树进行投票
"""
import numpy as np
from algorithms.decision_tree import CustomDecisionTree


class CustomRandomForest:
    """自定义随机森林实现"""
    
    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2, random_state=None):
        """
        初始化随机森林
        
        参数:
            n_estimators: 树的数量
            max_depth: 每棵树的最大深度
            min_samples_split: 分裂所需最小样本数
            random_state: 随机种子
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.trees = []
        self.is_classification = True
    
    def _bootstrap_sample(self, X, y):
        """生成Bootstrap样本"""
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        
        # 随机选择样本（有放回）
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]
    
    def fit(self, X, y):
        """训练模型"""
        # 判断是分类还是回归
        if len(np.unique(y)) < 20:  # 类别数少，认为是分类
            self.is_classification = True
        else:  # 连续值，认为是回归
            self.is_classification = False
        
        self.trees = []
        
        for i in range(self.n_estimators):
            # Bootstrap采样
            X_sample, y_sample = self._bootstrap_sample(X, y)
            
            # 创建决策树
            tree = CustomDecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split
            )
            
            # 训练树
            tree.fit(X_sample, y_sample)
            self.trees.append(tree)
    
    def _predict_sample(self, X):
        """预测单个样本"""
        predictions = []
        
        for tree in self.trees:
            pred = tree.predict(X.reshape(1, -1))[0]
            predictions.append(pred)
        
        if self.is_classification:
            # 投票决定类别
            unique, counts = np.unique(predictions, return_counts=True)
            return unique[np.argmax(counts)]
        else:
            # 回归：计算平均值
            return np.mean(predictions)
    
    def predict(self, X):
        """预测"""
        return np.array([self._predict_sample(x) for x in X])
    
    def predict_proba(self, X):
        """预测概率（仅分类）"""
        if not self.is_classification:
            raise ValueError("predict_proba only available for classification")
        
        probabilities = []
        
        for x in X:
            predictions = []
            for tree in self.trees:
                pred = tree.predict(x.reshape(1, -1))[0]
                predictions.append(pred)
            
            # 计算每个类别的投票比例
            unique, counts = np.unique(predictions, return_counts=True)
            prob = np.zeros(len(unique))
            for i, cls in enumerate(unique):
                prob[i] = counts[i] / len(predictions)
            
            probabilities.append(prob)
        
        return np.array(probabilities)
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'random_state': self.random_state
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


class CustomRandomForestClassifier(CustomRandomForest):
    """分类随机森林"""
    pass


class CustomRandomForestRegressor(CustomRandomForest):
    """回归随机森林"""
    pass


"""
决策树 (Decision Tree) 实现
使用信息熵和信息增益
"""
import numpy as np


class CustomDecisionTree:
    """自定义决策树实现"""
    
    def __init__(self, max_depth=None, min_samples_split=2):
        """
        初始化决策树
        
        参数:
            max_depth: 最大深度
            min_samples_split: 分裂所需最小样本数
        """
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.tree = None
    
    def _entropy(self, y):
        """计算信息熵"""
        if len(y) == 0:
            return 0
        
        # 计算每个类别的频率
        _, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        
        # 计算熵
        entropy = -np.sum(probabilities * np.log2(probabilities))
        return entropy
    
    def _information_gain(self, parent, left, right):
        """计算信息增益"""
        # 父节点的熵
        parent_entropy = self._entropy(parent)
        
        # 加权平均子节点熵
        n = len(parent)
        left_entropy = self._entropy(left) if len(left) > 0 else 0
        right_entropy = self._entropy(right) if len(right) > 0 else 0
        weighted_entropy = (len(left) / n) * left_entropy + (len(right) / n) * right_entropy
        
        return parent_entropy - weighted_entropy
    
    def _best_split(self, X, y):
        """找到最佳分裂点"""
        best_gain = -1
        best_feature = None
        best_threshold = None
        
        n_features = X.shape[1]
        
        for feature_idx in range(n_features):
            # 获取该特征的所有唯一值
            feature_values = np.unique(X[:, feature_idx])
            
            for threshold in feature_values:
                # 分裂数据
                left_mask = X[:, feature_idx] <= threshold
                right_mask = X[:, feature_idx] > threshold
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                # 计算信息增益
                gain = self._information_gain(y, y[left_mask], y[right_mask])
                
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold
    
    def _build_tree(self, X, y, depth=0):
        """递归构建决策树"""
        n_samples, n_features = X.shape
        
        # 停止条件
        if (self.max_depth is not None and depth >= self.max_depth) or \
           n_samples < self.min_samples_split or \
           len(np.unique(y)) == 1:
            # 返回叶子节点（多数类）
            unique, counts = np.unique(y, return_counts=True)
            return {'class': unique[np.argmax(counts)]}
        
        # 找到最佳分裂
        feature, threshold = self._best_split(X, y)
        
        if feature is None:
            # 无法继续分裂
            unique, counts = np.unique(y, return_counts=True)
            return {'class': unique[np.argmax(counts)]}
        
        # 分裂数据
        left_mask = X[:, feature] <= threshold
        right_mask = X[:, feature] > threshold
        
        # 构建子树
        left_tree = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right_tree = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        
        return {
            'feature': feature,
            'threshold': threshold,
            'left': left_tree,
            'right': right_tree
        }
    
    def fit(self, X, y):
        """训练模型"""
        self.tree = self._build_tree(X, y)
    
    def _predict_sample(self, sample, tree):
        """预测单个样本"""
        if 'class' in tree:
            return tree['class']
        
        feature = tree['feature']
        threshold = tree['threshold']
        
        if sample[feature] <= threshold:
            return self._predict_sample(sample, tree['left'])
        else:
            return self._predict_sample(sample, tree['right'])
    
    def predict(self, X):
        """预测"""
        return np.array([self._predict_sample(sample, self.tree) for sample in X])
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


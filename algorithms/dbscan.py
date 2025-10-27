"""
DBSCAN 聚类算法实现
基于密度的聚类算法
"""
import numpy as np


class CustomDBSCAN:
    """自定义DBSCAN聚类实现"""
    
    def __init__(self, eps=0.5, min_samples=5):
        """
        初始化DBSCAN模型
        
        参数:
            eps: 邻域半径
            min_samples: 形成簇所需的最小样本数
        """
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None
        self.core_sample_indices_ = None
    
    def _euclidean_distance(self, point1, point2):
        """计算欧氏距离"""
        return np.sqrt(np.sum((point1 - point2) ** 2))
    
    def _find_neighbors(self, X, point_idx):
        """找到指定点的邻居"""
        neighbors = []
        for i in range(len(X)):
            if self._euclidean_distance(X[point_idx], X[i]) <= self.eps:
                neighbors.append(i)
        return neighbors
    
    def _expand_cluster(self, X, labels, point_idx, cluster_id, neighbors, min_samples):
        """扩展簇"""
        labels[point_idx] = cluster_id
        
        i = 0
        while i < len(neighbors):
            current_point = neighbors[i]
            
            # 如果该点还没有被分配到任何簇
            if labels[current_point] == -2:  # -2 表示噪声点候选
                labels[current_point] = cluster_id
            
            # 如果该点还没有被访问过
            elif labels[current_point] == -1:  # -1 表示未访问
                labels[current_point] = cluster_id
                
                # 找到该点的邻居
                current_neighbors = self._find_neighbors(X, current_point)
                
                # 如果是核心点，将其邻居添加到列表中
                if len(current_neighbors) >= min_samples:
                    neighbors.extend(current_neighbors)
            
            i += 1
    
    def fit(self, X, y=None):
        """训练模型"""
        self.X = X  # 保存训练数据用于预测
        n_samples = len(X)
        labels = np.full(n_samples, -1)  # -1 表示未访问
        cluster_id = 0
        
        for i in range(n_samples):
            # 如果该点已经被处理过，跳过
            if labels[i] != -1:
                continue
            
            # 找到邻居
            neighbors = self._find_neighbors(X, i)
            
            # 如果邻居数量少于min_samples，标记为噪声
            if len(neighbors) < self.min_samples:
                labels[i] = -2  # -2 表示噪声点
            else:
                # 否则，扩展簇
                self._expand_cluster(X, labels, i, cluster_id, neighbors, self.min_samples)
                cluster_id += 1
        
        self.labels_ = labels
        
        # 将噪声点标记为-1（sklearn的约定）
        self.labels_[self.labels_ == -2] = -1
        
        # 找到核心样本索引
        self.core_sample_indices_ = []
        for i in range(n_samples):
            neighbors = self._find_neighbors(X, i)
            if len(neighbors) >= self.min_samples:
                self.core_sample_indices_.append(i)
        
        return self
    
    def fit_predict(self, X, y=None):
        """训练并预测"""
        self.fit(X, y)
        return self.labels_
    
    def predict(self, X_new):
        """预测新样本的簇标签"""
        # 对于新样本，找到最近的核心点
        labels_new = np.full(len(X_new), -1)  # 默认为噪声
        
        for i in range(len(X_new)):
            if self.core_sample_indices_ is None or len(self.core_sample_indices_) == 0:
                continue
            
            # 计算到所有核心点的距离
            distances = [self._euclidean_distance(X_new[i], self.X[n]) 
                        for n in self.core_sample_indices_]
            
            # 如果最近的核心点在eps范围内，分配相同的簇标签
            if min(distances) <= self.eps:
                nearest_core_idx = self.core_sample_indices_[np.argmin(distances)]
                labels_new[i] = self.labels_[nearest_core_idx]
        
        return labels_new
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'eps': self.eps,
            'min_samples': self.min_samples
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


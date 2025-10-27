"""
K-Means 聚类算法实现
使用迭代优化质心位置
"""
import numpy as np


class CustomKMeans:
    """自定义K-Means聚类实现"""
    
    def __init__(self, n_clusters=3, max_iter=300, random_state=None):
        """
        初始化K-Means模型
        
        参数:
            n_clusters: 聚类数量
            max_iter: 最大迭代次数
            random_state: 随机种子
        """
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
    
    def _initialize_centroids(self, X):
        """初始化质心"""
        np.random.seed(self.random_state)
        n_samples, n_features = X.shape
        
        # 随机选择质心
        centroids = np.zeros((self.n_clusters, n_features))
        for i in range(self.n_clusters):
            centroids[i] = X[np.random.randint(n_samples)]
        
        return centroids
    
    def _assign_clusters(self, X):
        """分配样本到最近的质心"""
        n_samples = X.shape[0]
        assignments = np.zeros(n_samples, dtype=int)
        
        for i in range(n_samples):
            distances = np.sqrt(np.sum((X[i] - self.centroids) ** 2, axis=1))
            assignments[i] = np.argmin(distances)
        
        return assignments
    
    def _update_centroids(self, X, assignments):
        """更新质心位置"""
        new_centroids = np.zeros((self.n_clusters, X.shape[1]))
        
        for i in range(self.n_clusters):
            cluster_samples = X[assignments == i]
            if len(cluster_samples) > 0:
                new_centroids[i] = np.mean(cluster_samples, axis=0)
            else:
                # 如果某个簇为空，重新随机初始化
                new_centroids[i] = X[np.random.randint(X.shape[0])]
        
        return new_centroids
    
    def fit(self, X):
        """训练模型"""
        # 初始化质心
        self.centroids = self._initialize_centroids(X)
        
        for i in range(self.max_iter):
            # 分配样本到最近的质心
            assignments = self._assign_clusters(X)
            
            # 更新质心
            new_centroids = self._update_centroids(X, assignments)
            
            # 检查收敛
            if np.allclose(self.centroids, new_centroids):
                break
            
            self.centroids = new_centroids
        
        self.labels_ = self._assign_clusters(X)
    
    def predict(self, X):
        """预测新样本的聚类"""
        return self._assign_clusters(X)
    
    def fit_predict(self, X):
        """训练并预测"""
        self.fit(X)
        return self.labels_
    
    def get_params(self, deep=True):
        """sklearn兼容接口"""
        return {
            'n_clusters': self.n_clusters,
            'max_iter': self.max_iter,
            'random_state': self.random_state
        }
    
    def set_params(self, **params):
        """sklearn兼容接口"""
        for key, value in params.items():
            setattr(self, key, value)
        return self


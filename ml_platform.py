# ml_platform.py - 机器学习十大算法测试平台

import numpy as np
import pandas as pd
from dlframe import WebManager, Logger

# --- Scikit-learn 导入 ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, fetch_california_housing, load_digits

# 自定义算法实现 - 全部都是自己的实现！
from algorithms import (
    CustomLogisticRegression,
    CustomLinearRegression,
    CustomGaussianNB,
    CustomDecisionTree,
    CustomKMeans,
    CustomDBSCAN,
    CustomRandomForestClassifier,
    CustomRandomForestRegressor,
    CustomGradientBoostingClassifier,
    CustomSVC,
    CustomSVR,
)

# XGBoost
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost not available, skipping...")


# 评估指标
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, r2_score, silhouette_score

# ==============================================================================
# 1. 数据集加载函数
# ==============================================================================

def load_iris_dataset():
    """加载鸢尾花数据集（分类）"""
    data = load_iris()
    return data.data, data.target, "鸢尾花数据集"

def load_wine_dataset():
    """加载红酒数据集（分类）"""
    data = load_wine()
    return data.data, data.target, "红酒数据集"

def load_breast_cancer_dataset():
    """加载乳腺癌数据集（分类）"""
    data = load_breast_cancer()
    return data.data, data.target, "乳腺癌数据集"

def load_housing_dataset():
    """加载加州房价数据集（回归）"""
    try:
        data = fetch_california_housing()
        return data.data, data.target, "加州房价数据集"
    except Exception as e:
        print(f"加州房价数据集下载失败: {e}")
        print("使用红酒数据集作为替代（转换为回归任务）...")
        # 使用红酒数据集作为替代，但只取前两个特征做回归
        from sklearn.datasets import load_wine
        data = load_wine()
        # 只取前两个特征，使用第一个特征作为目标（回归）
        X = data.data[:, :2]  # 只取前两个特征
        y = data.data[:, 0]   # 使用第一个特征作为回归目标
        return X, y, "红酒数据集(回归)"

# ==============================================================================
# 2. 算法包装器
# ==============================================================================

class MLAlgorithmWrapper:
    """机器学习算法统一包装器"""
    
    def __init__(self, algorithm_class, algorithm_name, task_type, logger, **kwargs):
        self.algorithm_class = algorithm_class
        self.algorithm_name = algorithm_name
        self.task_type = task_type  # 'classification', 'regression', 'clustering'
        self.logger = logger
        self.kwargs = kwargs
        self.model = None
        self.results = {}
        
    def train_and_evaluate(self, X_train, y_train, X_test, y_test=None):
        """训练和评估模型"""
        self.logger.print(f"开始训练 {self.algorithm_name}...")
        
        # 创建模型实例
        import inspect
        sig = inspect.signature(self.algorithm_class.__init__)
        valid_kwargs = {k: v for k, v in self.kwargs.items() if k in sig.parameters}
        
        self.model = self.algorithm_class(**valid_kwargs)
        
        if self.task_type == 'clustering':
            # 聚类算法
            self.model.fit(X_train)
            clusters = self.model.predict(X_train)
            self.results['clusters'] = clusters
            
            # 计算轮廓系数
            try:
                silhouette = silhouette_score(X_train, clusters)
                self.results['silhouette_score'] = silhouette
                self.logger.print(f"轮廓系数: {silhouette:.4f}")
            except:
                self.logger.print("无法计算轮廓系数")
                
        else:
            # 分类或回归算法
            self.model.fit(X_train, y_train)
            predictions = self.model.predict(X_test)
            
            if self.task_type == 'classification':
                # 分类指标
                accuracy = accuracy_score(y_test, predictions)
                precision = precision_score(y_test, predictions, average='weighted')
                recall = recall_score(y_test, predictions, average='weighted')
                f1 = f1_score(y_test, predictions, average='weighted')
                
                self.results = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'predictions': predictions
                }
                
                self.logger.print(f"准确率: {accuracy:.4f}")
                self.logger.print(f"精确率: {precision:.4f}")
                self.logger.print(f"召回率: {recall:.4f}")
                self.logger.print(f"F1分数: {f1:.4f}")
                
            elif self.task_type == 'regression':
                # 回归指标
                mse = mean_squared_error(y_test, predictions)
                r2 = r2_score(y_test, predictions)
                
                self.results = {
                    'mse': mse,
                    'r2_score': r2,
                    'predictions': predictions
                }
                
                self.logger.print(f"均方误差: {mse:.4f}")
                self.logger.print(f"R²分数: {r2:.4f}")
        
        self.logger.print(f"{self.algorithm_name} 训练完成！")
        return self.results

# ==============================================================================
# 3. 主程序
# ==============================================================================

if __name__ == '__main__':
    with WebManager(host='0.0.0.0', port=8765) as manager:
        
        logger = Logger.get_logger('机器学习十大算法平台')
        logger.print('='*20, '机器学习十大算法测试平台', '='*20)
        logger.print('平台已启动，等待前端连接...')

        # 注册数据集
        dataset_loader = manager.register('数据集', {
            '鸢尾花数据集': load_iris_dataset,
            '红酒数据集': load_wine_dataset,
            '乳腺癌数据集': load_breast_cancer_dataset,
            '加州房价数据集': load_housing_dataset,
        })

        # 注册分类算法 - 全部使用自定义实现
        classification_algorithms = manager.register('分类算法', {
            '逻辑回归(分类)': CustomLogisticRegression,     # ✅ 自定义
            '随机森林(分类)': CustomRandomForestClassifier,  # ✅ 自定义
            '决策树(分类)': CustomDecisionTree,              # ✅ 自定义
            '支持向量机(分类)': CustomSVC,                   # ✅ 自定义
            '朴素贝叶斯(分类)': CustomGaussianNB,            # ✅ 自定义
            '梯度提升(分类)': CustomGradientBoostingClassifier,  # ✅ 自定义
        })

        # 注册回归算法 - 全部使用自定义实现
        regression_algorithms = manager.register('回归算法', {
            '线性回归(回归)': CustomLinearRegression,       # ✅ 自定义
            '随机森林(回归)': CustomRandomForestRegressor, # ✅ 自定义
            '支持向量回归(回归)': CustomSVR,               # ✅ 自定义
        })

        # 注册聚类算法 - 全部自定义！
        clustering_algorithms = manager.register('聚类算法', {
            'K-Means(聚类)': CustomKMeans,              # ✅ 自定义
            'DBSCAN(聚类)': CustomDBSCAN,               # ✅ 自定义
        })

        # 注册XGBoost（如果可用）
        if XGBOOST_AVAILABLE:
            regression_algorithms.element_dict['XGBoost(回归)'] = XGBRegressor


        # 注册超参数
        # 分类算法超参数
        svm_c = manager.register('SVM正则化参数C', {'0.1': 0.1, '1.0': 1.0, '10.0': 10.0})
        svm_kernel = manager.register('SVM核函数', {'rbf': 'rbf', 'linear': 'linear', 'poly': 'poly'})
        rf_n_estimators = manager.register('随机森林树数量', {'50': 50, '100': 100, '200': 200})
        
        # 聚类算法超参数
        kmeans_clusters = manager.register('K-Means聚类数', {'2': 2, '3': 3, '4': 4, '5': 5})
        dbscan_eps = manager.register('DBSCAN邻域半径', {'0.5': 0.5, '1.0': 1.0, '1.5': 1.5})
        

        # 注册算法包装器
        algorithm_wrapper = manager.register('算法包装器', 'MLAlgorithmWrapper', MLAlgorithmWrapper, display=False)
        
        # 注册数据预处理函数
        train_test_split_func = manager.register('数据分割', 'train_test_split', train_test_split, display=False)
        scaler_class = manager.register('标准化器', 'StandardScaler', StandardScaler, display=False)

        # 等待前端连接和请求
        logger.print("等待前端连接...")
        logger.print("前端页面地址: http://localhost:5173")
        logger.print("="*50)
        
        # 定义机器学习执行流程
        def execute_ml_pipeline(config):
            """执行机器学习流程"""
            logger.print("开始执行机器学习流程...")
            
            # 1. 加载数据集
            dataset_result = dataset_loader()
            X, y, dataset_name = dataset_result[0], dataset_result[1], dataset_result[2]
            logger.print(f"数据集已加载: {dataset_name}")
            logger.print(f"数据形状: {X.shape}, 目标形状: {y.shape}")

            # 2. 数据预处理
            # 根据数据集类型决定任务类型
            if '房价' in dataset_name:
                task_type = 'regression'
                algorithm_selector = regression_algorithms
                logger.print("检测到回归任务")
            else:
                task_type = 'classification'
                algorithm_selector = classification_algorithms
                logger.print("检测到分类任务")

            # 数据分割
            split_result = train_test_split_func(X, y, test_size=0.3, random_state=42)
            X_train, X_test, y_train, y_test = split_result[0], split_result[1], split_result[2], split_result[3]
            
            # 数据标准化
            scaler = scaler_class()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            logger.print("数据预处理完成")

            # 3. 训练和评估算法
            # 根据任务类型选择算法
            if task_type == 'classification':
                # 使用分类算法
                algorithm_class = algorithm_selector()
                algorithm_name = list(classification_algorithms.keys())[0]  # 默认选择第一个
                
                # 根据算法类型设置超参数
                kwargs = {}
                    
            elif task_type == 'regression':
                # 使用回归算法
                algorithm_class = algorithm_selector()
                algorithm_name = list(regression_algorithms.keys())[0]  # 默认选择第一个
                kwargs = {}

            # 创建算法包装器并训练
            wrapper = algorithm_wrapper(
                algorithm_class=algorithm_class,
                algorithm_name=algorithm_name,
                task_type=task_type,
                logger=logger,
                **kwargs
            )
            
            # 训练和评估
            results = wrapper.train_and_evaluate(X_train_scaled, y_train, X_test_scaled, y_test)
            
            # 4. 生成可视化结果
            logger.print("生成可视化结果...")
            
            # 生成混淆矩阵（分类任务）
            if task_type == 'classification' and 'predictions' in results:
                from sklearn.metrics import confusion_matrix
                import matplotlib.pyplot as plt
                import seaborn as sns
                
                cm = confusion_matrix(y_test, results['predictions'])
                
                # 创建混淆矩阵图
                plt.figure(figsize=(8, 6))
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
                plt.title(f'{algorithm_name} - 混淆矩阵')
                plt.xlabel('预测值')
                plt.ylabel('真实值')
                
                # 转换为numpy数组用于imshow
                fig = plt.gcf()
                fig.canvas.draw()
                img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                
                logger.imshow(img_array)
                plt.close()

            # 生成特征重要性图（如果支持）
            if hasattr(wrapper.model, 'feature_importances_'):
                import matplotlib.pyplot as plt
                
                feature_importance = wrapper.model.feature_importances_
                top_features = np.argsort(feature_importance)[-10:]  # 取前10个重要特征
                
                plt.figure(figsize=(10, 6))
                plt.barh(range(len(top_features)), feature_importance[top_features])
                plt.yticks(range(len(top_features)), [f'特征{i}' for i in top_features])
                plt.xlabel('特征重要性')
                plt.title(f'{algorithm_name} - 特征重要性')
                
                fig = plt.gcf()
                fig.canvas.draw()
                img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
                img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
                
                logger.imshow(img_array)
                plt.close()

            logger.print("="*20, "机器学习流程执行完成", "="*20)
            logger.print(f"最终结果: {results}")
        
        # 将执行函数注册到manager中
        manager.register('执行流程', 'execute_ml_pipeline', execute_ml_pipeline, display=False)

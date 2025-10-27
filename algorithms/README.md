# 自定义算法实现

本项目包含了5个机器学习算法的自定义实现，替代了sklearn的基础实现。

## 已实现的算法

### 1. 逻辑回归 (CustomLogisticRegression)
**文件:** `algorithms/logistic_regression.py`

- **实现方法:** 梯度下降法
- **关键特性:**
  - 使用Sigmoid激活函数
  - 交叉熵损失函数
  - L2正则化
  - 自动收敛检测

### 2. 线性回归 (CustomLinearRegression)
**文件:** `algorithms/linear_regression.py`

- **实现方法:** 正规方程法 + 梯度下降法
- **关键特性:**
  - 正规方程 (O(n³)) 快速求解
  - 支持梯度下降作为备选
  - 可选截距项
  - R²分数计算

### 3. 朴素贝叶斯 (CustomGaussianNB)
**文件:** `algorithms/naive_bayes.py`

- **实现方法:** 高斯分布假设
- **关键特性:**
  - 计算每个类别的均值和方差
  - 使用对数概率避免下溢
  - 自动类别检测

### 4. 决策树 (CustomDecisionTree)
**文件:** `algorithms/decision_tree.py`

- **实现方法:** 信息增益分裂
- **关键特性:**
  - 信息熵计算
  - 信息增益优化
  - 最大深度限制
  - 最小样本分裂

### 5. K-Means聚类 (CustomKMeans)
**文件:** `algorithms/kmeans.py`

- **实现方法:** 迭代优化
- **关键特性:**
  - 随机初始化质心
  - 距离最小化分配
  - 质心更新
  - 自动收敛检测

## 继续使用sklearn的算法

以下高级算法仍然使用sklearn（因为它们太复杂，难以自己实现）：

- **支持向量机 (SVC)** - SVM算法
- **随机森林 (RandomForest)** - 集成学习方法
- **梯度提升 (GradientBoosting)** - 集成学习方法
- **DBSCAN** - 密度聚类
- **XGBoost** - 梯度提升树

## 使用方法

### 训练模型

```python
from algorithms import CustomLogisticRegression

# 创建模型
model = CustomLogisticRegression(learning_rate=0.01, max_iter=1000, C=1.0)

# 训练
model.fit(X_train, y_train)

# 预测
predictions = model.predict(X_test)
```

### 在项目中使用

这些自定义算法已经集成到 `ml_platform.py` 中：

- **逻辑回归(分类)** → 使用 `CustomLogisticRegression`
- **线性回归(回归)** → 使用 `CustomLinearRegression`
- **朴素贝叶斯(分类)** → 使用 `CustomGaussianNB`
- **决策树(分类)** → 使用 `CustomDecisionTree`
- **K-Means(聚类)** → 使用 `CustomKMeans`

## 算法实现细节

### 1. 逻辑回归
- 使用梯度下降优化
- 损失函数：交叉熵 + L2正则化
- 学习率：可调节
- 自动收敛检测

### 2. 线性回归
- 优先使用正规方程 (Closed-form solution)
- 备选梯度下降
- 支持截距项
- 计算R²分数

### 3. 朴素贝叶斯
- 假设特征独立
- 高斯分布假设
- 计算类先验概率
- 使用对数概率避免数值问题

### 4. 决策树
- 信息熵计算
- 信息增益最大化
- 递归分裂
- 早停机制 (最大深度、最小样本)

### 5. K-Means
- 随机初始化质心
- 欧氏距离计算
- 迭代更新质心
- 自动收敛检测

## 与sklearn的兼容性

所有自定义算法都实现了sklearn的接口：
- `fit(X, y)` - 训练
- `predict(X)` - 预测
- `get_params()` - 获取参数
- `set_params()` - 设置参数

因此可以无缝替换sklearn的算法！


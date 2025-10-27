# ml_benchmark2024wx.py - 机器学习十大算法基准测试平台（使用自定义算法）

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from PIL import Image
import os
import datetime
import pandas as pd
import inspect
from dlframe import WebManager, Logger

# --- Scikit-learn 导入 ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

# 评估指标
from sklearn.metrics import (
    accuracy_score, mean_squared_error, silhouette_score,
    classification_report, f1_score, r2_score, calinski_harabasz_score,
    confusion_matrix, precision_score, recall_score
)

# --- 确保图片保存目录存在 ---
IMAGE_SAVE_DIR = "images"
if not os.path.exists(IMAGE_SAVE_DIR):
    os.makedirs(IMAGE_SAVE_DIR)

# --- 数据集加载函数 ---
def load_iris_dataset():
    """加载鸢尾花数据集（分类）"""
    df = pd.read_csv('datasets/iris.csv')
    # 跳过第一列（索引列），最后一行是目标
    X = df.iloc[:, 1:-1].values
    y = df.iloc[:, -1].values
    # 将类别转换为数字
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y)
    return X, y, "鸢尾花数据集"

def load_breast_cancer_dataset():
    """加载乳腺癌数据集（分类）"""
    df = pd.read_csv('datasets/breast-cancer-dataset.csv')
    # 分离特征和目标
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    # 将类别转换为数字
    from sklearn.preprocessing import LabelEncoder
    le = LabelEncoder()
    y = le.fit_transform(y)
    return X, y, "乳腺癌数据集"

def load_wine_quality_dataset():
    """加载红酒质量数据集（分类/回归）"""
    df = pd.read_csv('datasets/winequality-red.csv', sep=';')
    # 分离特征和目标
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    return X, y, "红酒质量数据集"

def load_california_housing_dataset():
    """加载加州房价数据集（回归）"""
    # 读取训练集
    df_train = pd.read_csv('datasets/california-house-prices/train.csv')
    # 读取测试集
    df_test = pd.read_csv('datasets/california-house-prices/test.csv')
    
    # 合并数据集
    df = pd.concat([df_train, df_test], ignore_index=True)
    
    # 随机采样以加快训练速度（对大数据集）
    max_samples = 10000
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    
    # 选择关键的数值特征列（房价相关）
    key_features = ['Bedrooms', 'Bathrooms', 'Full bathrooms', 'Total interior livable area', 
                    'Lot', 'Year built', 'Garage spaces', 'Total spaces',
                    'Elementary School Score', 'Middle School Score', 'High School Score',
                    'Tax assessed value']
    
    # 找到价格列
    price_cols = [col for col in df.columns if 'price' in col.lower() and 'Price' in col]
    
    if price_cols and 'Sold' not in price_cols[0]:
        price_col = 'Sold Price' if 'Sold Price' in df.columns else price_cols[0]
    else:
        price_col = 'Sold Price' if 'Sold Price' in df.columns else df.columns[-1]
    
    # 只使用数值列作为特征
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 排除ID列和价格列
    feature_cols = [col for col in numeric_cols if col.lower() != 'id' and col != price_col]
    
    # 限制特征数量以提高性能
    if len(feature_cols) > 12:
        feature_cols = feature_cols[:12]
    
    if len(feature_cols) == 0:
        # 如果没有特征列，使用除最后一列外的所有列
        feature_cols = df.columns[:-1].tolist()
    
    # 只选择数值列并确保类型正确
    X_df = df[feature_cols].select_dtypes(include=[np.number]).copy()
    
    # 确保所有列都是float类型
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors='coerce').astype(float)
    
    # 填充缺失值
    X_df = X_df.fillna(0.0)
    
    # 处理目标变量
    y_df = pd.to_numeric(df[price_col], errors='coerce').fillna(0.0).astype(float)
    
    # 转换为numpy数组
    X = X_df.values
    y = y_df.values
    
    # 检查数据有效性
    if X.size == 0 or y.size == 0:
        raise ValueError("数据集为空，无法进行训练")
    
    # 过滤掉无效数据
    # 使用更安全的方法检查有效性
    X_finite = np.isfinite(X).all(axis=1)
    y_finite = np.isfinite(y)
    y_positive = y > 0
    
    mask = X_finite & y_finite & y_positive
    
    if mask.sum() == 0:
        raise ValueError("数据集没有有效的数据点")
    
    X = X[mask]
    y = y[mask]
    
    return X, y, "加州房价数据集"

def fig_to_numpy(fig, save_path=None):
    """将 matplotlib 的 figure 对象转换为 NumPy 数组, 并可选择保存到本地。"""
    if save_path:
        try:
            fig.savefig(save_path, format='png', bbox_inches='tight', dpi=150)
        except Exception as e:
            print(f"警告: 保存图片到 {save_path} 失败: {e}")

    buf = BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    img = Image.open(buf)
    return np.array(img)

# --- 模型包装器 ---
class ClassifierWrapper:
    """分类模型包装器"""
    def __init__(self, model_class, logger, **kwargs):
        self.model_class = model_class
        self.kwargs = kwargs
        self.logger = logger
        self.model = None

    def train(self, X_train, y_train):
        self.logger.print("实例化并开始训练分类模型...")
        self.model = self.model_class(**self.kwargs)
        self.model.fit(X_train, y_train)
        self.logger.print("训练完成。")

    def evaluate(self, X_test, y_test):
        if self.model is None: 
            self.logger.print("错误：模型未训练！")
            return
        
        self.logger.print("开始评估模型...")
        predictions = self.model.predict(X_test)
        
        accuracy = accuracy_score(y_test, predictions)
        self.logger.print(f"--- 准确率 (Accuracy): {accuracy:.4f}")
        
        f1 = f1_score(y_test, predictions, average='weighted')
        self.logger.print(f"--- F1 分数 (Weighted F1-Score): {f1:.4f}")
        
        self.logger.print("\n--- 分类报告 (Classification Report):")
        report = classification_report(y_test, predictions)
        self.logger.print(report)

        self.logger.print("\n--- 混淆矩阵 (Confusion Matrix):")
        try:
            cm = confusion_matrix(y_test, predictions)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_title('Confusion Matrix')
            ax.set_xlabel('Predicted Labels')
            ax.set_ylabel('True Labels')

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(IMAGE_SAVE_DIR, f"classification_confusion_matrix_{timestamp}.png")
            
            img_np = fig_to_numpy(fig, save_path=filename)
            self.logger.print(f"混淆矩阵图表已保存到: {filename}")

            self.logger.imshow(img_np)
            plt.close(fig)
        except Exception as e:
            self.logger.print(f"无法生成混淆矩阵图表: {e}")

class RegressorWrapper:
    """回归模型包装器"""
    def __init__(self, model_class, logger, **kwargs):
        self.model_class = model_class
        self.kwargs = kwargs
        self.logger = logger
        self.model = None

    def train(self, X_train, y_train):
        self.logger.print("实例化并开始训练回归模型...")
        self.model = self.model_class(**self.kwargs)
        self.model.fit(X_train, y_train)
        self.logger.print("训练完成。")

    def evaluate(self, X_test, y_test):
        if self.model is None: 
            self.logger.print("错误：模型未训练！")
            return
        
        self.logger.print("开始评估模型...")
        predictions = self.model.predict(X_test)
        
        mse = mean_squared_error(y_test, predictions)
        self.logger.print(f"--- 均方误差 (MSE): {mse:.4f}")
        rmse = np.sqrt(mse)
        self.logger.print(f"--- 均方根误差 (RMSE): {rmse:.4f}")
        r2 = r2_score(y_test, predictions)
        self.logger.print(f"--- R² 分数 (R-squared): {r2:.4f}")

        self.logger.print("\n--- 真实值 vs 预测值 (True vs. Predicted):")
        try:
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.scatter(y_test, predictions, edgecolors=(0, 0, 0), alpha=0.6)
            ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
            ax.set_xlabel('True Values')
            ax.set_ylabel('Predictions')
            ax.set_title('True Values vs. Predictions')

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = os.path.join(IMAGE_SAVE_DIR, f"regression_scatter_{timestamp}.png")
            
            img_np = fig_to_numpy(fig, save_path=filename)
            self.logger.print(f"散点图已保存到: {filename}")

            self.logger.imshow(img_np)
            plt.close(fig)
        except Exception as e:
            self.logger.print(f"无法生成散点图: {e}")

class ClustererWrapper:
    """聚类模型包装器"""
    def __init__(self, model_class, logger, **kwargs):
        self.model_class = model_class
        self.kwargs = kwargs
        self.logger = logger
        self.model = None

    def train_and_evaluate(self, X):
        self.logger.print("实例化并开始执行聚类...")
        self.model = self.model_class(**self.kwargs)
        
        if hasattr(self.model, 'fit_predict'):
            clusters = self.model.fit_predict(X)
        else:
            self.model.fit(X)
            clusters = self.model.labels_
        
        self.logger.print("聚类完成。")
        self.logger.print(f"前10个样本的聚类标签: {clusters[:10]}\n")
        
        self.logger.print("开始评估聚类效果...")
        try:
            silhouette = silhouette_score(X, clusters)
            self.logger.print(f"--- 轮廓系数 (Silhouette Score): {silhouette:.4f} (越接近1越好)")
            
            calinski = calinski_harabasz_score(X, clusters)
            self.logger.print(f"--- C-H 指数 (Calinski-Harabasz): {calinski:.4f} (越高越好)")
        except ValueError as e:
            self.logger.print(f"无法计算评估指标: {e}")

# 扩展 WebManager 以支持超参数
class ExtendedWebManager(WebManager):
    def __init__(self, host='0.0.0.0', port=8765, parallel=False):
        super().__init__(host=host, port=port, parallel=parallel)
        self.host = host
        self.port = port
    
    def start(self, host=None, port=None) -> None:
        """覆盖 start 方法以支持超参数传递"""
        if host is None: host = self.host
        if port is None: port = self.port
        
        import asyncio
        import json
        import websockets
        import traceback
        
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        
        async def onRecv(socket, path=None):
            msgIdx = -1
            from dlframe.WebManager import SendSocket
            sendSocket = SendSocket(socket)
            
            async for message in socket:
                msgIdx += 1
                message_data = json.loads(message)
                
                # 检查消息格式
                if not all([key in message_data.keys() for key in ['type', 'params']]):
                    response = json.dumps({
                        'status': 500, 
                        'data': 'no key param'
                    })
                    await socket.send(response)
                else:
                    if message_data['type'] == 'overview':
                        inspect_data = self.inspect()
                        print(f'[DEBUG] inspect() 返回的数据: {inspect_data}')
                        print(f'[DEBUG] inspect() 数据类型: {type(inspect_data)}')
                        response = json.dumps({
                            'status': 200, 
                            'type': 'overview', 
                            'data': inspect_data
                        }, ensure_ascii=False)
                        await socket.send(response)

                    elif message_data['type'] == 'run':
                        params = message_data['params']
                        print(f'[DEBUG] 收到运行请求，params: {params}')
                        print(f'[DEBUG] params 中的 params: {params.get("params")}')
                        
                        # 转换前端配置格式
                        conf = {}
                        if 'choices' in params:
                            choices = params['choices']
                            if '数据集' in choices:
                                conf['数据集'] = choices['数据集']
                            if '算法类型' in choices and '具体算法' in choices:
                                conf[choices['算法类型']] = choices['具体算法']
                            if 'params' in params:
                                # 修复：转换 Proxy 对象为普通字典
                                hyperparams_from_frontend = dict(params['params'])
                                print(f'[DEBUG] 从前端提取的超参数: {hyperparams_from_frontend}')
                                conf.update(hyperparams_from_frontend)
                        else:
                            conf = params
                        
                        print(f'[DEBUG] 最终配置 conf: {conf}')

                        # 不要填充默认值 - 前端已经发送了正确的配置
                        # 这避免了为未选择的算法类型添加默认值
                        
                        print(f'[DEBUG] 使用前端发送的配置，不填充默认值')

                        def image2base64(img):
                            import base64
                            from io import BytesIO
                            from PIL import Image
                            image_pil = Image.fromarray(img)
                            # 如果图片是 RGBA 模式，转换为 RGB
                            if image_pil.mode == 'RGBA':
                                # 创建白色背景
                                background = Image.new('RGB', image_pil.size, (255, 255, 255))
                                background.paste(image_pil, mask=image_pil.split()[3])  # 使用 Alpha 通道作为 mask
                                image_pil = background
                            # 确保是 RGB 模式
                            elif image_pil.mode != 'RGB':
                                image_pil = image_pil.convert('RGB')
                            
                            buffer = BytesIO()
                            image_pil.save(buffer, format='JPEG')
                            buffer.seek(0)
                            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
                            return image_base64

                        def send_message(msg_data):
                            if msg_data['type'] == 'print':
                                sendSocket.send(json.dumps({
                                    'status': 200, 
                                    'type': 'print', 
                                    'data': {
                                        'content': '[{}]: '.format(msg_data['name']) + ' '.join([str(_) for _ in msg_data['args']]) + getattr(msg_data['kwargs'], 'end', '\n')
                                    }
                                }))
                            elif msg_data['type'] == 'imshow':
                                # 图片消息格式
                                base64_img = image2base64(msg_data['args'])
                                print(f'[DEBUG] 发送图片消息，base64长度: {len(base64_img)}')
                                sendSocket.send(json.dumps({
                                    'status': 200, 
                                    'type': 'imshow', 
                                    'data': base64_img
                                }))
                        
                        Logger.global_trigger = send_message
                        
                        for logger_instance in Logger.loggers.values():
                            if logger_instance.trigger is None:
                                logger_instance.trigger = Logger.global_trigger

                        # 执行机器学习流程
                        def run_ml_with_hyperparams(conf_local):
                            logger = Logger.get_logger('机器学习十大算法平台')
                            logger.print('开始执行机器学习流程...')

                            # 加载数据集
                            ds_node = self.class_type_name2node.get('数据集')
                            assert ds_node is not None, '未注册数据集'
                            assert conf_local.get('数据集') in ds_node.element_dict, '数据集未找到'
                            logger.print(f'开始加载数据集: {conf_local["数据集"]}')
                            loader = ds_node.element_dict[conf_local['数据集']]
                            logger.print('正在读取文件...')
                            result = loader()
                            X, y, dataset_name = result[0], result[1], result[2]
                            logger.print(f'数据集已加载: {dataset_name}')
                            logger.print(f'数据形状: {X.shape}, 目标形状: {y.shape if y is not None else "无（聚类）"}')
                            if X.shape[0] > 0:
                                logger.print(f'数据范围: X最小={X.min():.2f}, X最大={X.max():.2f}')
                                if y is not None:
                                    logger.print(f'目标范围: y最小={y.min():.2f}, y最大={y.max():.2f}')

                            # 确定任务类型和算法
                            logger.print(f'[DEBUG] 当前配置: {conf_local}')
                            algo_type = None
                            algo_choice = None
                            
                            # 先尝试匹配数据集对应的算法类型
                            # 红酒质量数据集 -> 回归算法
                            if '红酒质量' in dataset_name and '回归算法' in conf_local:
                                algo_type = '回归算法'
                                algo_choice = conf_local['回归算法']
                                logger.print(f'[DEBUG] 红酒质量数据集匹配回归算法: {algo_choice}')
                            elif '房价' in dataset_name and '回归算法' in conf_local:
                                algo_type = '回归算法'
                                algo_choice = conf_local['回归算法']
                                logger.print(f'[DEBUG] 房价数据集匹配回归算法: {algo_choice}')
                            else:
                                # 遍历所有算法类型
                                for possible_type in ['分类算法', '回归算法', '聚类算法']:
                                    if possible_type in conf_local:
                                        algo_type = possible_type
                                        algo_choice = conf_local[possible_type]
                                        logger.print(f'[DEBUG] 找到算法类型: {algo_type}, 算法选择: {algo_choice}')
                                        break
                            
                            if algo_type is None:
                                # 根据数据集名称判断任务类型
                                if '房价' in dataset_name:
                                    algo_type = '回归算法'
                                else:
                                    algo_type = '分类算法'
                                logger.print(f'[DEBUG] 使用默认算法类型: {algo_type}')
                            
                            algo_node = self.class_type_name2node.get(algo_type)
                            assert algo_node is not None, f'未注册{algo_type}'
                            
                            if algo_choice is None:
                                algo_choice = next(iter(algo_node.element_dict.keys()))
                                logger.print(f'[DEBUG] 使用默认算法: {algo_choice}')
                            
                            logger.print(f'[DEBUG] 最终算法类型: {algo_type}, 算法: {algo_choice}')
                            assert algo_choice in algo_node.element_dict, f'{algo_type}未找到: {algo_choice}'
                            algo_class = algo_node.element_dict[algo_choice]
                            
                            is_reg = (algo_type == '回归算法')
                            is_clustering = (algo_type == '聚类算法')
                            
                            logger.print(f'[DEBUG] is_reg={is_reg}, is_clustering={is_clustering}')

                            # 数据预处理
                            if not is_clustering:
                                if y is None:
                                    logger.print('警告：聚类任务不应该使用此分支，使用原始数据')
                                    X_scaled = StandardScaler().fit_transform(X)
                                else:
                                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
                                    scaler = StandardScaler()
                                    X_train_scaled = scaler.fit_transform(X_train)
                                    X_test_scaled = scaler.transform(X_test)
                                    logger.print('数据预处理完成')
                            
                            # 准备超参数 - 排除数据集选择和算法类型选择
                            exclude_keys = ['数据集'] + [key for key in conf_local.keys() if '算法' in key]
                            all_hyperparams = {k: v for k, v in conf_local.items() if k not in exclude_keys}
                            
                            # 过滤超参数 - 只保留算法类接受的参数
                            init_signature = inspect.signature(algo_class.__init__)
                            valid_params = set(init_signature.parameters.keys()) - {'self'}
                            hyperparams = {k: v for k, v in all_hyperparams.items() if k in valid_params}
                            
                            logger.print(f'提取的超参数: {hyperparams}')
                            
                            # 训练和评估
                            if is_clustering:
                                # 聚类任务
                                logger.print(f'开始聚类任务: {algo_choice}')
                                
                                # 标准化数据
                                scaler = StandardScaler()
                                X_scaled = scaler.fit_transform(X)
                                
                                model = algo_class(**hyperparams)
                                if hasattr(model, 'fit_predict'):
                                    clusters = model.fit_predict(X_scaled)
                                elif hasattr(model, 'fit'):
                                    model.fit(X_scaled)
                                    clusters = model.labels_
                                else:
                                    clusters = model.predict(X_scaled)
                                
                                logger.print(f'聚类完成，共 {len(np.unique(clusters))} 个簇')
                                
                                metrics_data = {
                                    'Number of Clusters': str(len(np.unique(clusters)))
                                }
                                
                                try:
                                    silhouette = silhouette_score(X_scaled, clusters)
                                    logger.print(f'轮廓系数: {silhouette:.4f}')
                                    metrics_data['Silhouette Score'] = f'{silhouette:.4f}'
                                    
                                    # 尝试计算 Calinski-Harabasz 指数
                                    ch_score = calinski_harabasz_score(X_scaled, clusters)
                                    logger.print(f'C-H指数: {ch_score:.4f}')
                                    metrics_data['Calinski-Harabasz'] = f'{ch_score:.4f}'
                                except Exception as e:
                                    logger.print(f'无法计算评估指标: {e}')
                                
                                # 发送性能指标到前端
                                sendSocket.send(json.dumps({
                                    'status': 200,
                                    'type': 'metrics',
                                    'data': metrics_data
                                }))
                            elif is_reg:
                                # 回归任务
                                logger.print('='*20 + ' 进入回归任务分支 ' + '='*20)
                                logger.print(f'开始回归任务: {algo_choice}')
                                logger.print('提示: 对于红酒质量数据集，线性回归通常效果更好')
                                logger.print(f'训练集大小: {X_train_scaled.shape[0]} 样本')
                                logger.print(f'特征数量: {X_train_scaled.shape[1]}')
                                logger.print('正在实例化模型...')
                                model = algo_class(**hyperparams)
                                logger.print('开始训练模型...')
                                model.fit(X_train_scaled, y_train)
                                logger.print('模型训练完成，开始预测...')
                                preds = model.predict(X_test_scaled)
                                logger.print('预测完成')
                                
                                mse = mean_squared_error(y_test, preds)
                                rmse = np.sqrt(mse)
                                r2 = r2_score(y_test, preds)
                                
                                logger.print(f'均方误差(MSE): {mse:.4f}')
                                logger.print(f'均方根误差(RMSE): {rmse:.4f}')
                                logger.print(f'R²分数: {r2:.4f}')
                                
                                # 发送性能指标到前端
                                metrics_data = {
                                    'MSE': f'{mse:.4f}',
                                    'RMSE': f'{rmse:.4f}',
                                    'R²': f'{r2:.4f}'
                                }
                                sendSocket.send(json.dumps({
                                    'status': 200, 
                                    'type': 'metrics',
                                    'data': metrics_data
                                }))
                                
                                # 绘制散点图
                                logger.print('开始绘制散点图...')
                                fig, ax = plt.subplots(figsize=(8, 8))
                                ax.scatter(y_test, preds, alpha=0.6)
                                ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                                ax.set_xlabel('True Values')
                                ax.set_ylabel('Predictions')
                                ax.set_title('True vs. Predicted')
                                
                                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                                filename = os.path.join(IMAGE_SAVE_DIR, f"regression_{timestamp}.png")
                                logger.print(f'保存图片到: {filename}')
                                img_np = fig_to_numpy(fig, save_path=filename)
                                logger.print('发送散点图到前端...')
                                logger.imshow(img_np)
                                plt.close(fig)
                                logger.print('散点图已发送')
                            else:
                                # 分类任务
                                logger.print(f'开始分类任务: {algo_choice}')
                                model = algo_class(**hyperparams)
                                model.fit(X_train_scaled, y_train)
                                preds = model.predict(X_test_scaled)
                                
                                acc = accuracy_score(y_test, preds)
                                f1 = f1_score(y_test, preds, average='weighted')
                                prec = precision_score(y_test, preds, average='weighted', zero_division=0)
                                rec = recall_score(y_test, preds, average='weighted', zero_division=0)
                                
                                # 调试输出
                                logger.print(f'训练集大小: {X_train_scaled.shape}, 测试集大小: {X_test_scaled.shape}')
                                # 使用 value_counts 而不是 bincount，因为它能处理任意整数
                                from collections import Counter
                                unique_test, counts_test = np.unique(y_test, return_counts=True)
                                unique_pred, counts_pred = np.unique(preds, return_counts=True)
                                logger.print(f'真实标签: {dict(zip(unique_test, counts_test))}')
                                logger.print(f'预测标签: {dict(zip(unique_pred, counts_pred))}')
                                logger.print(f'准确率(Accuracy): {acc:.4f}')
                                logger.print(f'精确率(Precision): {prec:.4f}')
                                logger.print(f'召回率(Recall): {rec:.4f}')
                                logger.print(f'F1分数: {f1:.4f}')
                                
                                # 如果准确率是1.0，给出说明
                                if acc == 1.0:
                                    logger.print('注意: 模型在测试集上达到100%准确率，这可能是由于：')
                                    logger.print('  1. 数据集比较简单（鸢尾花、乳腺癌等经典数据集）')
                                    logger.print('  2. 模型配置较为合理')
                                    logger.print('  3. 固定随机种子导致的训练/测试集分割')
                                
                                # 发送性能指标到前端
                                metrics_data = {
                                    'Accuracy': f'{acc:.4f}',
                                    'Precision': f'{prec:.4f}',
                                    'Recall': f'{rec:.4f}',
                                    'F1-Score': f'{f1:.4f}'
                                }
                                sendSocket.send(json.dumps({
                                    'status': 200,
                                    'type': 'metrics',
                                    'data': metrics_data
                                }))
                                
                                # 绘制混淆矩阵
                                cm = confusion_matrix(y_test, preds)
                                fig, ax = plt.subplots(figsize=(8, 6))
                                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
                                ax.set_title('Confusion Matrix')
                                ax.set_xlabel('Predicted')
                                ax.set_ylabel('Actual')
                                
                                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                                filename = os.path.join(IMAGE_SAVE_DIR, f"confusion_{timestamp}.png")
                                img_np = fig_to_numpy(fig, save_path=filename)
                                logger.imshow(img_np)
                                plt.close(fig)
                            
                            logger.print('='*20 + ' 流程完成 ' + '='*20)

                        try:
                            run_ml_with_hyperparams(conf)
                        except Exception as e:
                            response = json.dumps({
                                'status': 200, 
                                'type': 'print', 
                                'data': {
                                    'content': traceback.format_exc()
                                }
                            })
                            await socket.send(response)
                    
                    else:
                        # 未知消息类型
                        response = json.dumps({
                            'status': 500, 
                            'data': 'unknown message type'
                        })
                        await socket.send(response)

        async def run():
            async with websockets.serve(onRecv, host, port):
                await asyncio.Future() 

        event_loop.run_until_complete(run())
        event_loop.run_forever()

if __name__ == '__main__':
    # 创建并注册组件
    manager = ExtendedWebManager(host='0.0.0.0', port=8765, parallel=False)
    
    logger = Logger.get_logger('机器学习十大算法基准测试平台')
    logger.print('='*20, '机器学习十大算法基准测试平台', '='*20)
    logger.print('平台已启动，等待前端连接...')

    # 注册数据集
    manager.register('数据集', {
        '鸢尾花数据集': load_iris_dataset,
        '乳腺癌数据集': load_breast_cancer_dataset,
        '红酒质量数据集': load_wine_quality_dataset,
    })

    # 注册分类算法 - 全部使用自定义实现（名称格式要与前端匹配，标注推荐数据集）
    manager.register('分类算法', {
        '逻辑回归(分类)★[鸢尾花/乳腺癌]': CustomLogisticRegression,
        '随机森林(分类)★[鸢尾花/乳腺癌/红酒]': CustomRandomForestClassifier,
        '决策树(分类)★[鸢尾花/乳腺癌/红酒]': CustomDecisionTree,
        '支持向量机(分类)★[鸢尾花/乳腺癌]': CustomSVC,
        '朴素贝叶斯(分类)★[鸢尾花/乳腺癌]': CustomGaussianNB,
        '梯度提升(分类)★[鸢尾花/乳腺癌]': CustomGradientBoostingClassifier,
    })

    # 注册回归算法 - 全部使用自定义实现（名称格式要与前端匹配，标注推荐数据集）
    manager.register('回归算法', {
        '线性回归(回归)★[红酒质量]': CustomLinearRegression,
        '随机森林(回归)★[红酒质量]': CustomRandomForestRegressor,
        '支持向量回归(回归)★[红酒质量]': CustomSVR,
    })

    # 注册聚类算法 - 全部自定义！（名称格式要与前端匹配，标注推荐数据集）
    manager.register('聚类算法', {
        'K-Means(聚类)★[鸢尾花/乳腺癌]': CustomKMeans,
        'DBSCAN(聚类)★[鸢尾花/乳腺癌/红酒]': CustomDBSCAN,
    })

    # 注意：超参数由前端硬编码提供（slider 配置），不需要在后端注册离散选项

    # 调试：查看注册后的 inspect 数据
    print("="*50)
    print("注册完成后的 inspect() 数据:")
    inspect_result = manager.inspect()
    print(f"数据类型: {type(inspect_result)}")
    print(f"数据内容: {inspect_result}")
    print("="*50)

    # 等待前端连接
    logger.print("等待前端连接...")
    logger.print("前端页面地址: http://localhost:5173")
    logger.print("="*50)
    logger.print("支持的任务类型:")
    logger.print("  - 分类任务: 逻辑回归, 随机森林, 决策树, 支持向量机, 朴素贝叶斯, 梯度提升")
    logger.print("  - 回归任务: 线性回归, 随机森林, 支持向量回归")
    logger.print("  - 聚类任务: K-Means, DBSCAN")
    logger.print("支持的数据集:")
    logger.print("  - 鸢尾花数据集 (推荐用于分类)")
    logger.print("  - 乳腺癌数据集 (推荐用于分类)")
    logger.print("  - 红酒质量数据集 (推荐用于回归，也可用于分类和聚类)")
    logger.print("="*50)
    logger.print("注意: 超参数调整功能已集成到算法中，前端将显示可调超参数")
    
    # 启动服务器
    manager.start()

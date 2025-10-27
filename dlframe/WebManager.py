import queue
import threading
import asyncio
import json
import websockets
import traceback

from dlframe.CalculationNodeManager import CalculationNodeManager
from dlframe.Logger import Logger

class SendSocket:
    def __init__(self, socket) -> None:
        self.sendBuffer = queue.Queue()
        self.socket = socket
        self.sendThread = threading.Thread(target=self.threadWorker, daemon=True)
        self.sendThread.start()

    def threadWorker(self):
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        event_loop.run_until_complete(self.sendWorker())

    async def sendWorker(self):
        while True:
            content = self.sendBuffer.get()
            await self.socket.send(content)

    def send(self, content: str):
        self.sendBuffer.put(content)

class WebManager(CalculationNodeManager):
    def __init__(self, host='0.0.0.0', port=8765, parallel=False) -> None:
        super().__init__(parallel=parallel)
        self.host = host
        self.port = port

    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is not None:
            raise exc_val
        self.start(self.host, self.port)

    def start(self, host=None, port=None) -> None:
        if host is None:
            host = self.host
        if port is None:
            port = self.port
        event_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(event_loop)
        async def onRecv(socket, path=None):
            msgIdx = -1
            sendSocket = SendSocket(socket)
            async for message in socket:
                msgIdx += 1
                message = json.loads(message)
                # print(msgIdx, message)

                # key error
                if not all([key in message.keys() for key in ['type', 'params']]):
                    response = json.dumps({
                        'status': 500, 
                        'data': 'no key param'
                    })
                    await socket.send(response)
                
                # key correct
                else:
                    if message['type'] == 'overview':
                        response = json.dumps({
                            'status': 200, 
                            'type': 'overview', 
                            'data': self.inspect()
                        })
                        await socket.send(response)

                    elif message['type'] == 'run':
                        params = message['params']
                        # 转换前端配置格式为后端期望的格式
                        conf = {}
                        if 'choices' in params:
                            choices = params['choices']
                            # 直接映射数据集
                            if '数据集' in choices:
                                conf['数据集'] = choices['数据集']
                            # 映射算法类型到具体算法
                            if '算法类型' in choices and '具体算法' in choices:
                                conf[choices['算法类型']] = choices['具体算法']
                            # 添加超参数
                            if 'params' in params:
                                conf.update(params['params'])
                        else:
                            conf = params

                        # 为未提供配置的可选元素填充默认值（取该元素的第一个选项）
                        try:
                            # 仅对前端可见的元素进行默认填充
                            for _node_id, element_name in self.element_nodes.items():
                                if element_name not in conf:
                                    node = self.class_type_name2node.get(element_name)
                                    if node and isinstance(node.element_dict, dict) and len(node.element_dict) > 0:
                                        first_option = next(iter(node.element_dict.keys()))
                                        conf[element_name] = first_option
                        except Exception:
                            pass

                        def image2base64(img):
                            import base64
                            from io import BytesIO
                            from PIL import Image

                            # 创建一个示例NumPy数组（图像）
                            image_np = img

                            # 将NumPy数组转换为PIL.Image对象
                            image_pil = Image.fromarray(image_np)

                            # 将PIL.Image对象保存为字节流
                            buffer = BytesIO()
                            image_pil.save(buffer, format='JPEG')
                            buffer.seek(0)

                            # 使用base64库将字节流编码为base64字符串
                            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')

                            return image_base64

                        Logger.global_trigger = lambda x: sendSocket.send(json.dumps({
                            'status': 200, 
                            'type': x['type'], 
                            'data': {
                                'content': '[{}]: '.format(x['name']) + ' '.join([str(_) for _ in x['args']]) + getattr(x['kwargs'], 'end', '\n') if x['type'] == 'print' \
                                    else image2base64(x['args'])
                            }
                        }))
                        for logger in Logger.loggers.values():
                            if logger.trigger is None:
                                logger.trigger = Logger.global_trigger

                        # 优先走内联的ML执行路径（避免图执行依赖）
                        def run_inline_ml(conf_local):
                            try:
                                from sklearn.model_selection import train_test_split
                                from sklearn.preprocessing import StandardScaler
                                from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix
                                import numpy as np
                                import matplotlib.pyplot as plt
                                import seaborn as sns

                                logger = Logger.get_logger('机器学习十大算法平台')
                                logger.print('开始执行机器学习流程...')

                                # 数据集
                                ds_node = self.class_type_name2node.get('数据集')
                                assert ds_node is not None, '未注册数据集'
                                assert conf_local.get('数据集') in ds_node.element_dict, '数据集未找到'
                                loader = ds_node.element_dict[conf_local['数据集']]
                                X, y, dataset_name = loader()
                                logger.print(f'数据集已加载: {dataset_name}')
                                logger.print(f'数据形状: {getattr(X, "shape", None)}, 目标形状: {getattr(y, "shape", None)}')

                                # 任务类型和算法 - 根据前端选择的算法类型判断
                                algo_type = None
                                algo_choice = None
                                
                                # 检查前端选择了哪种算法类型
                                for possible_type in ['分类算法', '回归算法', '聚类算法']:
                                    if possible_type in conf_local:
                                        algo_type = possible_type
                                        algo_choice = conf_local[possible_type]
                                        break
                                
                                # 如果没有明确选择，根据数据集名称推断
                                if algo_type is None:
                                    is_reg = '房价' in dataset_name
                                    algo_type = '回归算法' if is_reg else '分类算法'
                                
                                algo_node = self.class_type_name2node.get(algo_type)
                                assert algo_node is not None, f'未注册{algo_type}'
                                
                                if algo_choice is None:
                                    # 若前端未显式选择，取第一个
                                    algo_choice = next(iter(algo_node.element_dict.keys()))
                                
                                assert algo_choice in algo_node.element_dict, f'{algo_type}未找到: {algo_choice}'
                                algo_class = algo_node.element_dict[algo_choice]
                                
                                # 确定是否为回归任务
                                is_reg = (algo_type == '回归算法')

                                # 预处理
                                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
                                scaler = StandardScaler()
                                X_train_scaled = scaler.fit_transform(X_train)
                                X_test_scaled = scaler.transform(X_test)
                                logger.print('数据预处理完成')

                                # 训练
                                model = algo_class()
                                model.fit(X_train_scaled, y_train)
                                preds = model.predict(X_test_scaled)

                                # 评估
                                if is_reg:
                                    from sklearn.metrics import mean_absolute_error
                                    mse = mean_squared_error(y_test, preds)
                                    mae = mean_absolute_error(y_test, preds)
                                    r2 = r2_score(y_test, preds)
                                    logger.print(f'均方误差(MSE): {mse:.4f}')
                                    logger.print(f'平均绝对误差(MAE): {mae:.4f}')
                                    logger.print(f'R²分数: {r2:.4f}')
                                    
                                    # 发送指标数据
                                    metrics_data = {
                                        'MSE': f'{mse:.4f}',
                                        'MAE': f'{mae:.4f}',
                                        'R²': f'{r2:.4f}'
                                    }
                                    sendSocket.send(json.dumps({
                                        'status': 200,
                                        'type': 'metrics',
                                        'data': metrics_data
                                    }))
                                    
                                    # 生成回归可视化图表
                                    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
                                    
                                    # 1. 实际值 vs 预测值散点图
                                    ax1.scatter(y_test, preds, alpha=0.6)
                                    ax1.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
                                    ax1.set_xlabel('Actual Values', fontsize=10)
                                    ax1.set_ylabel('Predicted Values', fontsize=10)
                                    ax1.set_title('Actual vs Predicted', fontsize=12)
                                    
                                    # 2. 残差图
                                    residuals = y_test - preds
                                    ax2.scatter(preds, residuals, alpha=0.6)
                                    ax2.axhline(y=0, color='r', linestyle='--')
                                    ax2.set_xlabel('Predicted Values', fontsize=10)
                                    ax2.set_ylabel('Residuals', fontsize=10)
                                    ax2.set_title('Residual Plot', fontsize=12)
                                    
                                    # 3. 残差分布直方图
                                    ax3.hist(residuals, bins=20, alpha=0.7, edgecolor='black')
                                    ax3.set_xlabel('Residuals', fontsize=10)
                                    ax3.set_ylabel('Frequency', fontsize=10)
                                    ax3.set_title('Residual Distribution', fontsize=12)
                                    
                                    # 4. 预测误差分布
                                    errors = np.abs(residuals)
                                    ax4.hist(errors, bins=20, alpha=0.7, edgecolor='black', color='orange')
                                    ax4.set_xlabel('Absolute Error', fontsize=10)
                                    ax4.set_ylabel('Frequency', fontsize=10)
                                    ax4.set_title('Error Distribution', fontsize=12)
                                    
                                    plt.tight_layout()
                                    
                                    # 将图形保存到内存
                                    buf = BytesIO()
                                    fig.savefig(buf, format='png', bbox_inches='tight')
                                    buf.seek(0)
                                    
                                    # 转换为base64
                                    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                                    
                                    # 发送图像数据
                                    sendSocket.send(json.dumps({
                                        'status': 200,
                                        'type': 'imshow',
                                        'data': image_base64
                                    }))
                                    
                                    plt.close(fig)
                                    buf.close()
                                else:
                                    # 分类任务评估指标
                                    from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
                                    
                                    acc = accuracy_score(y_test, preds)
                                    precision = precision_score(y_test, preds, average='weighted')
                                    recall = recall_score(y_test, preds, average='weighted')
                                    f1 = f1_score(y_test, preds, average='weighted')
                                    
                                    # 计算ROC AUC（多分类用macro平均）
                                    try:
                                        roc_auc = roc_auc_score(y_test, model.predict_proba(X_test_scaled), multi_class='ovr', average='macro')
                                    except:
                                        roc_auc = 0.0  # 如果无法计算，设为0
                                    
                                    logger.print(f'准确率(Accuracy): {acc:.4f}')
                                    logger.print(f'精确率(Precision): {precision:.4f}')
                                    logger.print(f'召回率(Recall): {recall:.4f}')
                                    logger.print(f'F1分数: {f1:.4f}')
                                    logger.print(f'ROC AUC: {roc_auc:.4f}')
                                    
                                    # 发送指标数据
                                    metrics_data = {
                                        'Accuracy': f'{acc:.4f}',
                                        'Precision': f'{precision:.4f}',
                                        'Recall': f'{recall:.4f}',
                                        'F1-Score': f'{f1:.4f}',
                                        'ROC-AUC': f'{roc_auc:.4f}'
                                    }
                                    sendSocket.send(json.dumps({
                                        'status': 200,
                                        'type': 'metrics',
                                        'data': metrics_data
                                    }))
                                    
                                    # 生成分类可视化图表
                                    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))
                                    
                                    # 1. 混淆矩阵热图
                                    cm = confusion_matrix(y_test, preds)
                                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
                                    ax1.set_title('Confusion Matrix', fontsize=12)
                                    ax1.set_xlabel('Predicted', fontsize=10)
                                    ax1.set_ylabel('Actual', fontsize=10)
                                    
                                    # 2. 分类报告条形图
                                    metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
                                    metrics_values = [acc, precision, recall, f1, roc_auc]
                                    bars = ax2.bar(metrics_names, metrics_values, color=['skyblue', 'lightgreen', 'orange', 'pink', 'lightcoral'])
                                    ax2.set_title('Performance Metrics', fontsize=12)
                                    ax2.set_ylabel('Score', fontsize=10)
                                    ax2.set_ylim(0, 1)
                                    
                                    # 在条形图上添加数值标签
                                    for bar, value in zip(bars, metrics_values):
                                        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, 
                                                f'{value:.3f}', ha='center', va='bottom', fontsize=8)
                                    
                                    # 3. 预测分布饼图
                                    unique, counts = np.unique(preds, return_counts=True)
                                    ax3.pie(counts, labels=[f'Class {i}' for i in unique], autopct='%1.1f%%', startangle=90)
                                    ax3.set_title('Prediction Distribution', fontsize=12)
                                    
                                    # 4. 特征重要性（如果支持）
                                    if hasattr(model, 'feature_importances_'):
                                        feature_importance = model.feature_importances_
                                        top_features = np.argsort(feature_importance)[-10:]  # 取前10个重要特征
                                        ax4.barh(range(len(top_features)), feature_importance[top_features])
                                        ax4.set_yticks(range(len(top_features)))
                                        ax4.set_yticklabels([f'Feature {i}' for i in top_features])
                                        ax4.set_xlabel('Feature Importance', fontsize=10)
                                        ax4.set_title('Top 10 Feature Importance', fontsize=12)
                                    else:
                                        # 如果不支持特征重要性，显示预测准确率分布
                                        correct_predictions = (y_test == preds)
                                        correct_count = np.sum(correct_predictions)
                                        incorrect_count = len(y_test) - correct_count
                                        ax4.pie([correct_count, incorrect_count], 
                                               labels=['Correct', 'Incorrect'], 
                                               autopct='%1.1f%%', 
                                               colors=['lightgreen', 'lightcoral'])
                                        ax4.set_title('Prediction Accuracy', fontsize=12)
                                    
                                    plt.tight_layout()
                                    
                                    # 将图形保存到内存
                                    buf = BytesIO()
                                    fig.savefig(buf, format='png', bbox_inches='tight')
                                    buf.seek(0)
                                    
                                    # 转换为base64
                                    image_base64 = base64.b64encode(buf.read()).decode('utf-8')
                                    
                                    # 发送图像数据
                                    sendSocket.send(json.dumps({
                                        'status': 200,
                                        'type': 'imshow',
                                        'data': image_base64
                                    }))
                                    
                                    plt.close(fig)
                                    buf.close()

                                logger.print('='*20, '流程完成', '='*20)
                            except Exception as e:
                                raise

                        try:
                            # 直接运行内联流程
                            run_inline_ml(conf)
                        except Exception:
                            # 退回图执行（如仍配置了图）
                            try:
                                self.execute(conf)
                            except Exception as e:
                                response = json.dumps({
                                    'status': 200, 
                                    'type': 'print', 
                                    'data': {
                                        'content': traceback.format_exc()
                                    }
                                })
                                await socket.send(response)
                    
                    # unknown key
                    else:
                        response = json.dumps({
                            'status': 500, 
                            'data': 'unknown type'
                        })
                        await socket.send(response)

        async def run():
            async with websockets.serve(onRecv, host, port):
                await asyncio.Future() 

        event_loop.run_until_complete(run())
        event_loop.run_forever()
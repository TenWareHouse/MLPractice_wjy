export class WebSocketService {
  constructor(onMessageCallback) {
    this.onMessage = onMessageCallback;
    this.ws = null;
    this.isConnected = false;
  }

  connect(url) {
    if (this.ws && this.ws.readyState === WebSocket.OPEN) {
      this.ws.close();
    }

    this.ws = new WebSocket(url);
    this.isConnected = false;

    this.ws.onopen = () => {
      this.isConnected = true;
      this.onMessage({ 
        type: 'log', 
        payload: { message: 'WebSocket 连接成功' } 
      });
      
      // 连接后立即请求概览（后端要求必须带 params）
      this.ws.send(JSON.stringify({ 
        type: 'overview', 
        params: {} 
      }));
    };

    this.ws.onmessage = (evt) => {
      let msg;
      try { 
        msg = JSON.parse(evt.data); 
      } catch (e) {
        this.onMessage({ 
          type: 'log', 
          payload: { message: `解析消息失败: ${e.message}` } 
        });
        return;
      }

      const { status, type, data } = msg || {};

      // 处理后端返回的消息
      if (type === 'overview') {
        // 后端返回的元素概览，需要转换为前端期望的格式
        const transformedConfig = this.transformBackendConfig(data);
        this.onMessage({ 
          type: 'initialization', 
          payload: transformedConfig 
        });
      } else if (type === 'print') {
        // 后端日志消息
        this.onMessage({ 
          type: 'log', 
          payload: { message: data?.content || '' } 
        });
      } else if (type === 'imshow') {
        // 后端图片消息（base64）
        // data 可能是字符串或者 {content: "base64"}
        const base64Data = typeof data === 'string' ? data : data?.content;
        console.log('收到图像数据，类型:', typeof data, '长度:', base64Data?.length);
        this.onMessage({ 
          type: 'artifact', 
          payload: { 
            name: 'image', 
            data: { 
              base64: base64Data,
              type: 'image'
            } 
          } 
        });
      } else if (type === 'metrics') {
        // 后端指标消息
        this.onMessage({ 
          type: 'metrics', 
          payload: { data: data } 
        });
      } else {
        // 未知消息类型
        this.onMessage({ 
          type: 'log', 
          payload: { message: `未知消息类型: ${type}` } 
        });
      }
    };

    this.ws.onerror = (error) => {
      this.isConnected = false;
      this.onMessage({ 
        type: 'log', 
        payload: { message: 'WebSocket 连接错误' } 
      });
    };

    this.ws.onclose = () => {
      this.isConnected = false;
      this.onMessage({ 
        type: 'status', 
        payload: { state: 'disconnected' } 
      });
    };
  }

  // 将后端 inspect() 返回的数据转换为前端期望的格式
  transformBackendConfig(backendData) {
    console.log('后端返回的原始数据:', backendData);
    
    const elements = {};
    const hyperparameters = {};

    // 遍历后端返回的元素
    for (const [elementName, elementOptions] of Object.entries(backendData)) {
      if (Array.isArray(elementOptions)) {
        // 后端返回的都是数组格式
        elements[elementName] = elementOptions;
        
        // 为算法类型创建对应的超参数配置
        if (elementName.includes('算法')) {
          elementOptions.forEach(algorithmKey => {
            hyperparameters[algorithmKey] = this.getHyperparametersForAlgorithm(algorithmKey);
          });
        }
      }
    }

    console.log('转换后的前端配置:', { elements, hyperparameters });
    console.log('超参数详情:', hyperparameters);
    return {
      elements,
      hyperparameters
    };
  }

  // 根据算法类型返回对应的超参数配置
  getHyperparametersForAlgorithm(algorithmKey) {
    const hyperparamConfigs = {
      // 分类算法超参数（根据自定义算法的实际参数，带推荐数据集）
      '逻辑回归(分类)★[鸢尾花/乳腺癌]': {
        'C': { type: 'slider', min: 0.1, max: 10, step: 0.1, default: 1.0, label: '正则化参数C' },
        'max_iter': { type: 'slider', min: 100, max: 1000, step: 100, default: 100, label: '最大迭代次数' },
        'learning_rate': { type: 'slider', min: 0.001, max: 0.1, step: 0.001, default: 0.01, label: '学习率' }
      },
      '随机森林(分类)★[鸢尾花/乳腺癌/红酒]': {
        'n_estimators': { type: 'slider', min: 10, max: 100, step: 10, default: 50, label: '树的数量' },
        'max_depth': { type: 'slider', min: 3, max: 10, step: 1, default: 5, label: '最大深度' }
      },
      '决策树(分类)★[鸢尾花/乳腺癌/红酒]': {
        'max_depth': { type: 'slider', min: 3, max: 20, step: 1, default: 10, label: '最大深度' },
        'min_samples_split': { type: 'slider', min: 2, max: 20, step: 1, default: 2, label: '最小分割样本数' }
      },
      '支持向量机(分类)★[鸢尾花/乳腺癌]': {
        'C': { type: 'slider', min: 0.1, max: 10, step: 0.1, default: 1.0, label: '正则化参数C' },
        'kernel': { type: 'select', options: ['rbf', 'linear', 'poly'], default: 'rbf', label: '核函数' }
      },
      '朴素贝叶斯(分类)★[鸢尾花/乳腺癌]': {
        // 朴素贝叶斯不接受任何超参数，所以不配置
      },
      '梯度提升(分类)★[鸢尾花/乳腺癌]': {
        'n_estimators': { type: 'slider', min: 10, max: 100, step: 10, default: 50, label: '树的数量' },
        'learning_rate': { type: 'slider', min: 0.01, max: 0.3, step: 0.01, default: 0.1, label: '学习率' }
      },
      // 回归算法超参数（带推荐数据集）
      '线性回归(回归)★[红酒质量]': {
        'fit_intercept': { type: 'select', options: [true, false], default: true, label: '是否拟合截距' }
      },
      '随机森林(回归)★[红酒质量]': {
        'n_estimators': { type: 'slider', min: 10, max: 100, step: 10, default: 50, label: '树的数量' },
        'max_depth': { type: 'slider', min: 3, max: 10, step: 1, default: 5, label: '最大深度' }
      },
      '支持向量回归(回归)★[红酒质量]': {
        'C': { type: 'slider', min: 0.1, max: 10, step: 0.1, default: 1.0, label: '正则化参数C' },
        'kernel': { type: 'select', options: ['rbf', 'linear', 'poly'], default: 'rbf', label: '核函数' }
      },
      // 聚类算法超参数（带推荐数据集）
      'K-Means(聚类)★[鸢尾花/乳腺癌]': {
        'n_clusters': { type: 'slider', min: 2, max: 10, step: 1, default: 3, label: '聚类数' }
      },
      'DBSCAN(聚类)★[鸢尾花/乳腺癌/红酒]': {
        'eps': { type: 'slider', min: 0.1, max: 2.0, step: 0.1, default: 0.5, label: '邻域半径' },
        'min_samples': { type: 'slider', min: 2, max: 20, step: 1, default: 5, label: '最小样本数' }
      }
    };

    return hyperparamConfigs[algorithmKey] || {};
  }

  // 发送运行配置给后端
  sendRun(runConfig) {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      this.onMessage({ 
        type: 'log', 
        payload: { message: 'WebSocket 未连接，无法发送运行请求' } 
      });
      return;
    }

    // 发送运行请求，后端期望 { type: 'run', params: <配置> }
    this.ws.send(JSON.stringify({ 
      type: 'run', 
      params: runConfig 
    }));
    
    this.onMessage({ 
      type: 'log', 
      payload: { message: `发送运行请求: ${JSON.stringify(runConfig)}` } 
    });
  }

  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
      this.isConnected = false;
    }
  }
}

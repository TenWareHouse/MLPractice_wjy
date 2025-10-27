# ML Visualization Platform - Vue前端版本

这是机器学习可视化平台的Vue.js版本，保持了原有的界面设计和功能。

## 功能特性

- 机器学习算法配置面板
- 实时日志显示
- 性能指标展示
- 结果可视化（混淆矩阵等）
- 模拟WebSocket通信

## 技术栈

- **前端框架**: Vue 3 (Composition API)
- **构建工具**: Vite
- **样式**: Tailwind CSS
- **图表**: ECharts
- **图标**: Lucide

## 安装和运行

1. 安装依赖：
```bash
npm install
```

2. 启动开发服务器：
```bash
npm run dev
```

3. 构建生产版本：
```bash
npm run build
```

## 项目结构

```
src/
├── components/          # Vue组件
│   ├── ControlPanel.vue     # 控制面板
│   ├── LogPanel.vue         # 日志面板
│   ├── MetricsPanel.vue     # 指标面板
│   └── VisualizationPanel.vue # 可视化面板
├── services/            # 服务
│   └── mock_websocket_service.js # 模拟WebSocket服务
├── App.vue             # 主应用组件
└── main.js             # 应用入口
```

## 使用说明

1. 选择机器学习算法（SVM、KNN、决策树等）
2. 选择数据集（Iris、Wine、Boston Housing、Digits）
3. 配置超参数（如果算法支持）
4. 点击"Start Run"开始模拟训练
5. 查看实时日志、性能指标和可视化结果

当然可以！当你有了真实的后端，这个演示部分就可以删除了。让我告诉你哪些部分需要替换：



## 后端写好之后，可以删除的演示部分：

### 1. **MockWebSocketService** - 模拟服务
```javascript
// 这个文件可以完全删除
src/services/mock_websocket_service.js
```

### 2. **硬编码的模拟数据**
在MockWebSocketService中的这些数据：
- 算法列表（SVM、KNN等）
- 数据集列表（Iris、Wine等）
- 超参数配置
- 随机生成的指标和图表

## 需要替换的部分：

### 1. **WebSocket连接**
```javascript
// 当前：模拟连接
const mockService = new MockWebSocketService(handleMessage)

// 替换为：真实WebSocket
const ws = new WebSocket('ws://your-backend-url')
```

### 2. **数据获取**
```javascript
// 当前：硬编码数据
const initialData = { /* 硬编码 */ }

// 替换为：API调用
const response = await fetch('/api/algorithms')
const algorithms = await response.json()
```

### 3. **实验执行**
```javascript
// 当前：模拟执行
mockService.sendMessage({ type: 'execute', payload: config })

// 替换为：真实API调用
const response = await fetch('/api/experiments', {
  method: 'POST',
  body: JSON.stringify(config)
})
```

## 保留的部分：

### 1. **Vue组件结构** - 完全保留
- `ControlPanel.vue` - 控制面板
- `LogPanel.vue` - 日志面板
- `MetricsPanel.vue` - 指标面板
- `VisualizationPanel.vue` - 可视化面板

### 2. **UI界面** - 完全保留
- 所有样式和布局
- 用户交互逻辑
- 数据展示方式

### 3. **项目结构** - 完全保留
- Vue 3 + Vite 架构
- 组件化设计
- 状态管理

## 替换策略：

1. **保留前端架构**：Vue组件和UI设计
2. **替换数据源**：从模拟数据改为真实API
3. **更新通信方式**：从MockWebSocket改为真实WebSocket/HTTP
4. **保持用户体验**：界面和交互流程不变

## 优势：

- **前端代码复用**：不需要重写UI
- **渐进式替换**：可以逐步替换各个功能
- **保持一致性**：用户体验保持不变

所以当你有了后端，只需要**替换数据获取和通信部分**，前端界面和组件都可以继续使用！

export class MockWebSocketService {
    constructor(onMessageCallback) {
        this.onMessage = onMessageCallback;
        this.initialData = {
            elements: {
                "数据集": ["Iris", "Wine", "Boston Housing", "Digits"],
                "模型": {
                    "svm": "Support Vector Machine (SVM)",
                    "knn": "K-Nearest Neighbors (KNN)",
                    "decision_tree": "Decision Tree",
                    "random_forest": "Random Forest",
                    "logistic_regression": "Logistic Regression",
                    "naive_bayes": "Naive Bayes"
                }
            },
            hyperparameters: {
                "svm": {
                    "C": { type: 'slider', min: 0.1, max: 10, step: 0.1, default: 1.0, label: 'Regularization (C)' },
                    "kernel": { type: 'select', options: ['rbf', 'linear', 'poly'], default: 'rbf', label: 'Kernel' }
                },
                "knn": {
                    "n_neighbors": { type: 'slider', min: 1, max: 20, step: 1, default: 5, label: 'Neighbors (K)' }
                },
                "decision_tree": {
                    "max_depth": { type: 'slider', min: 1, max: 30, step: 1, default: 10, label: 'Max Depth' }
                },
                "random_forest": {},
                "logistic_regression": {},
                "naive_bayes": {}
            }
        };
    }

    connect() {
        setTimeout(() => {
            this.onMessage({
                type: 'initialization',
                payload: this.initialData
            });
        }, 500);
    }

    sendMessage(message) {
        if (message.type === 'execute') {
            this.simulateRun(message.payload);
        }
    }

    simulateRun(payload) {
        const { run_id } = payload;
        const steps = [
            { delay: 500, type: 'log', message: 'Preprocessing data...' },
            { delay: 1000, type: 'log', message: 'Starting model training...' },
            { delay: 2000, type: 'log', message: 'Training complete. Evaluating on test set...' },
            { delay: 2800, type: 'metrics', data: this.generateMetrics() },
            { delay: 3500, type: 'artifact', name: 'confusion_matrix', data: this.generateConfusionMatrix() },
            { delay: 3600, type: 'status', state: 'completed' }
        ];

        steps.forEach(step => {
            setTimeout(() => {
                const msg = {
                    type: step.type,
                    payload: { run_id }
                };
                if (step.message) msg.payload.message = step.message;
                if (step.data) msg.payload.data = step.data;
                if (step.name) msg.payload.name = step.name;
                if (step.state) msg.payload.state = step.state;
                this.onMessage(msg);
            }, step.delay);
        });
    }

    generateMetrics() {
        return {
            "Accuracy": (Math.random() * (0.99 - 0.85) + 0.85).toFixed(3),
            "Precision": (Math.random() * (0.98 - 0.82) + 0.82).toFixed(3),
            "Recall": (Math.random() * (0.98 - 0.83) + 0.83).toFixed(3),
            "F1-Score": (Math.random() * (0.97 - 0.84) + 0.84).toFixed(3),
        };
    }
    
    generateConfusionMatrix() {
        const labels = ['Class A', 'Class B', 'Class C'];
        const data = [];
        let maxVal = 0;
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 3; j++) {
                let val;
                if (i === j) {
                    val = Math.floor(Math.random() * 50) + 100;
                } else {
                    val = Math.floor(Math.random() * 10);
                }
                data.push([j, i, val]);
                if(val > maxVal) maxVal = val;
            }
        }
        
        return {
            tooltip: { trigger: 'item' },
            grid: { height: '75%', top: '10%', left: '15%', right: '10%' },
            xAxis: { type: 'category', data: labels, splitArea: { show: true }, name: 'Predicted', nameLocation: 'center', nameGap: 25 },
            yAxis: { type: 'category', data: labels, splitArea: { show: true }, name: 'True', nameLocation: 'center', nameGap: 40 },
            visualMap: {
                min: 0,
                max: maxVal,
                calculable: true,
                orient: 'horizontal',
                left: 'center',
                bottom: '0%',
                inRange: { color: ['#3B82F6', '#93C5FD', '#E0F2FE'] },
                textStyle: { color: '#d1d5db' }
            },
            series: [{
                name: 'Confusion Matrix',
                type: 'heatmap',
                data: data,
                label: { show: true, color: '#111827' },
                emphasis: { itemStyle: { shadowBlur: 10, shadowColor: 'rgba(0, 0, 0, 0.5)' } }
            }]
        };
    }
}

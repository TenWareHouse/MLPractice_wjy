<template>
  <div class="flex h-screen p-4 gap-4">
    <!-- Control Panel -->
    <ControlPanel 
      :config="config" 
      :is-running="isRunning"
      @run="handleRun" 
      @reset="handleReset"
    />
    
    <!-- Main Content -->
    <main class="flex-[2] flex flex-col gap-4">
      <section class="flex-1 flex flex-col bg-gray-800/50 backdrop-blur-sm rounded-xl border border-gray-700/80 p-5 overflow-hidden">
        <h2 class="text-lg font-semibold text-white mb-3">日志与指标</h2>
        <div class="flex-1 grid grid-rows-2 gap-4 overflow-hidden">
          <!-- Log Panel -->
          <LogPanel :logs="logs" />
          
          <!-- Metrics Panel -->
          <MetricsPanel :metrics="metrics" />
        </div>
      </section>
    </main>
    
    <!-- Visualization Panel -->
    <VisualizationPanel 
      :chart-data="chartData" 
      :chart-name="chartName"
    />
  </div>
</template>

<script>
import { ref, onMounted } from 'vue'
import ControlPanel from './components/ControlPanel.vue'
import LogPanel from './components/LogPanel.vue'
import MetricsPanel from './components/MetricsPanel.vue'
import VisualizationPanel from './components/VisualizationPanel.vue'
import { WebSocketService } from './services/websocket_service.js'

export default {
  name: 'App',
  components: {
    ControlPanel,
    LogPanel,
    MetricsPanel,
    VisualizationPanel
  },
  setup() {
    const config = ref(null)
    const logs = ref([])
    const metrics = ref({})
    const chartData = ref(null)
    const chartName = ref('')
    const isRunning = ref(false)
    let wsService = null

    const handleMessage = (message) => {
      const { type, payload } = message;
      
      switch (type) {
        case 'initialization':
          console.log('App收到初始化配置:', payload)
          console.log('配置中的超参数:', payload?.hyperparameters)
          config.value = payload
          addLog('INFO', 'Backend connection established.')
          addLog('RECV', 'Initialization data received.')
          break
        case 'log':
          addLog('INFO', payload.message)
          // 检测到"流程完成"消息时，重置运行状态
          if (payload.message && payload.message.includes('流程完成')) {
            isRunning.value = false
          }
          break
        case 'metrics':
          metrics.value = payload.data
          break
        case 'artifact':
          console.log('App收到artifact:', payload.name, '数据类型:', payload.data?.type, 'base64长度:', payload.data?.base64?.length)
          chartData.value = payload.data
          chartName.value = payload.name
          break
        case 'status':
          if (payload.state === 'completed' || payload.state === 'error') {
            addLog('INFO', `Run ${payload.run_id} finished with state: ${payload.state}.`)
            isRunning.value = false
          }
          break
        default:
          addLog('WARN', `Unknown message type received: ${type}`)
      }
    }

    const addLog = (type, message) => {
      logs.value.push({
        type,
        message,
        timestamp: new Date().toLocaleTimeString()
      })
    }

    const handleRun = (runConfig) => {
      if (!runConfig) return

      // 清空之前的数据
      logs.value = []
      metrics.value = {}
      chartData.value = null
      chartName.value = ''
      isRunning.value = true

      const runId = `run-${Date.now().toString().slice(-6)}`
      addLog('SENT', `Execute request ${runId}`)
      addLog('INFO', `Algorithm: ${runConfig.choices['具体算法']}, Dataset: ${runConfig.choices['数据集']}`)

      wsService.sendRun(runConfig)
    }

    const handleReset = () => {
      logs.value = []
      metrics.value = {}
      chartData.value = null
      chartName.value = ''
      addLog('INFO', 'Interface cleared.')
    }

    onMounted(() => {
      wsService = new WebSocketService(handleMessage)
      wsService.connect('ws://127.0.0.1:8765')
    })

    return {
      config,
      logs,
      metrics,
      chartData,
      chartName,
      isRunning,
      handleRun,
      handleReset
    }
  }
}
</script>
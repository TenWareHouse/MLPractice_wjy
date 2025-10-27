<template>
  <aside class="w-1/3 flex flex-col bg-gray-800/50 backdrop-blur-sm rounded-xl border border-gray-700/80 p-5">
    <h2 class="text-lg font-semibold text-white mb-3 flex items-center">
      结果可视化
    </h2>
    <div 
      ref="chartContainer" 
      class="flex-1 bg-gray-900/70 rounded-lg p-4 flex items-center justify-center"
    >
        <p v-if="!chartData" class="text-gray-500">
          运行实验以查看可视化结果。
        </p>
        <img v-else-if="chartData?.type === 'image'" 
             :src="`data:image/png;base64,${chartData.base64}`" 
             class="max-w-full max-h-full object-contain" 
             alt="可视化结果" />
    </div>
  </aside>
</template>

<script>
import { ref, watch, onMounted, onUnmounted, nextTick } from 'vue'
import * as echarts from 'echarts'

export default {
  name: 'VisualizationPanel',
  props: {
    chartData: {
      type: Object,
      default: null
    },
    chartName: {
      type: String,
      default: ''
    }
  },
  setup(props) {
    const chartContainer = ref(null)
    let chartInstance = null

    const initChart = () => {
      if (!chartContainer.value) return
      
      chartInstance = echarts.init(chartContainer.value, 'dark', { renderer: 'svg' })
      
      // 监听窗口大小变化
      const handleResize = () => {
        if (chartInstance) {
          chartInstance.resize()
        }
      }
      
      window.addEventListener('resize', handleResize)
      
      // 清理函数
      return () => {
        window.removeEventListener('resize', handleResize)
      }
    }

    const renderChart = () => {
      if (!chartInstance || !props.chartData) return

      const finalOptions = {
        ...props.chartData,
        backgroundColor: 'transparent',
        title: {
          text: props.chartName.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()),
          left: 'center',
          textStyle: {
            color: '#d1d5db'
          }
        },
      }

      chartInstance.setOption(finalOptions, true)
      chartInstance.resize()
    }

    const clearChart = () => {
      if (chartInstance) {
        chartInstance.clear()
        chartInstance.dispose()
        chartInstance = null
      }
    }

    // 监听图表数据变化
    watch(() => props.chartData, (newData) => {
      console.log('VisualizationPanel收到新数据:', newData)
      if (newData) {
        if (newData.type === 'image') {
          console.log('收到图片数据，base64长度:', newData.base64?.length)
        } else {
          nextTick(() => {
            renderChart()
          })
        }
      } else {
        clearChart()
      }
    })

    onMounted(() => {
      nextTick(() => {
        initChart()
        if (props.chartData) {
          renderChart()
        }
      })
    })

    onUnmounted(() => {
      clearChart()
    })

    return {
      chartContainer
    }
  }
}
</script>

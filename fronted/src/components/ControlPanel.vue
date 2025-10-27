<template>
  <aside class="flex flex-col w-1/5 min-w-[280px] max-w-[350px] bg-gray-800/50 backdrop-blur-sm rounded-xl border border-gray-700/80 p-5 space-y-6 overflow-y-auto custom-scrollbar">
    <header>
      <h1 class="text-xl font-bold text-white tracking-wide">机器学习控制面板</h1>
      <p class="text-sm text-gray-400">配置并运行实验</p>
    </header>

    <div class="space-y-2">
      <label for="algorithm-selector" class="text-sm font-medium text-gray-300">算法类型</label>
      <div class="custom-select-wrapper">
        <select 
          id="algorithm-type-selector" 
          v-model="selectedAlgorithmType" 
          @change="updateAlgorithmOptions"
          class="custom-select"
        >
          <template v-for="(algorithms, type) in config?.elements || {}" :key="type">
            <option 
              v-if="type && type.includes('算法')"
              :value="type"
            >
              {{ type }}
            </option>
          </template>
        </select>
      </div>
    </div>

    <div class="space-y-2">
      <label for="algorithm-selector" class="text-sm font-medium text-gray-300">具体算法</label>
      <div class="custom-select-wrapper">
        <select 
          id="algorithm-selector" 
          v-model="selectedAlgorithm" 
          @change="updateHyperparameterForm"
          class="custom-select"
        >
          <option 
            v-for="algorithm in currentAlgorithmOptions" 
            :key="algorithm" 
            :value="algorithm"
          >
            {{ algorithm }}
          </option>
        </select>
      </div>
    </div>

    <div class="space-y-2">
      <label for="dataset-selector" class="text-sm font-medium text-gray-300">数据集</label>
      <div class="custom-select-wrapper">
        <select 
          id="dataset-selector" 
          v-model="selectedDataset" 
          class="custom-select"
        >
          <option 
            v-for="dataset in config?.elements?.数据集 || []" 
            :key="dataset" 
            :value="dataset"
          >
            {{ dataset }}
          </option>
        </select>
      </div>
    </div>
    
    <div class="border-t border-gray-700/60 my-2"></div>

    <div id="hyperparameter-container" class="space-y-4 flex-grow">
      <h3 class="text-md font-semibold text-white">超参数</h3>
      <div id="hyperparameter-form" class="space-y-4">
          <div v-if="!hasHyperparameters" class="text-sm text-gray-500 text-center py-4">
            选择算法以查看其参数。
          </div>
        <div v-else>
          <div v-for="(param, key) in currentHyperparameters" :key="key" class="space-y-2">
            <label :for="`param-${key}`" class="text-sm font-medium text-gray-400">
              {{ param.label }}
            </label>

            <!-- Slider Input -->
            <div v-if="param.type === 'slider'" class="flex items-center gap-4">
              <input 
                type="range" 
                :id="`param-${key}`"
                v-model.number="hyperparameters[key]"
                :min="param.min" 
                :max="param.max" 
                :step="param.step" 
                class="custom-slider flex-grow"
              >
              <input 
                type="number" 
                :id="`param-${key}-value`"
                v-model.number="hyperparameters[key]"
                class="custom-input-number w-20"
              >
            </div>

            <!-- Select Input -->
            <div v-else-if="param.type === 'select'" class="custom-select-wrapper">
              <select 
                :id="`param-${key}`"
                v-model="hyperparameters[key]"
                class="custom-select"
              >
                <option 
                  v-for="option in param.options" 
                  :key="option" 
                  :value="option"
                >
                  {{ option }}
                </option>
              </select>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div class="pt-4 border-t border-gray-700/60">
      <div class="flex gap-3">
        <button 
          @click="handleRun"
          :disabled="!canRun"
          class="custom-button-primary flex-grow"
          :class="{ 'opacity-50 cursor-not-allowed': !canRun }"
        >
          <span>{{ runButtonText }}</span>
        </button>
        <button @click="handleReset" class="custom-button-secondary">
          <span>重置</span>
        </button>
      </div>
    </div>
  </aside>
</template>

<script>
import { ref, computed, watch, onMounted } from 'vue'

export default {
  name: 'ControlPanel',
  props: {
    config: {
      type: Object,
      default: null
    },
    isRunning: {
      type: Boolean,
      default: false
    }
  },
  emits: ['run', 'reset'],
  setup(props, { emit }) {
    const selectedAlgorithmType = ref('')
    const selectedAlgorithm = ref('')
    const selectedDataset = ref('')
    const hyperparameters = ref({})

    const currentAlgorithmOptions = computed(() => {
      if (!props.config || !selectedAlgorithmType.value || !props.config.elements) return []
      return props.config.elements[selectedAlgorithmType.value] || []
    })

    const currentHyperparameters = computed(() => {
      if (!props.config || !selectedAlgorithm.value || !props.config.hyperparameters) {
        console.log('超参数计算失败:', {
          hasConfig: !!props.config,
          selectedAlgorithm: selectedAlgorithm.value,
          hasHyperparameters: !!props.config?.hyperparameters
        })
        return {}
      }
      const result = props.config.hyperparameters[selectedAlgorithm.value] || {}
      console.log('当前超参数:', selectedAlgorithm.value, result)
      return result
    })

    const hasHyperparameters = computed(() => {
      return Object.keys(currentHyperparameters.value).length > 0
    })

    const canRun = computed(() => {
      return props.config && selectedAlgorithmType.value && selectedAlgorithm.value && selectedDataset.value && !props.isRunning
    })

    const runButtonText = computed(() => {
      return props.isRunning ? '运行中...' : '开始运行'
    })

    const updateAlgorithmOptions = () => {
      if (!props.config || !selectedAlgorithmType.value) return
      
      const algorithms = props.config.elements[selectedAlgorithmType.value] || []
      if (algorithms.length > 0) {
        // 如果当前选择的算法不在新的算法列表中，选择第一个
        if (!selectedAlgorithm.value || !algorithms.includes(selectedAlgorithm.value)) {
          selectedAlgorithm.value = algorithms[0]
        }
        updateHyperparameterForm()
      }
    }

    const updateHyperparameterForm = () => {
      if (!props.config || !selectedAlgorithm.value) {
        console.log('updateHyperparameterForm失败:', {
          hasConfig: !!props.config,
          selectedAlgorithm: selectedAlgorithm.value
        })
        return
      }
      
      const params = props.config.hyperparameters[selectedAlgorithm.value] || {}
      console.log('updateHyperparameterForm:', selectedAlgorithm.value, '参数:', params)
      console.log('参数键名:', Object.keys(params))
      console.log('参数详情:', JSON.stringify(params, null, 2))
      const newParams = {}
      
      Object.keys(params).forEach(key => {
        newParams[key] = params[key].default
      })
      
      hyperparameters.value = newParams
      console.log('设置超参数值:', newParams)
    }

    const getConfiguration = () => {
      if (!props.config || !selectedAlgorithmType.value || !selectedAlgorithm.value || !selectedDataset.value) return null

      return {
        choices: {
          "数据集": selectedDataset.value,
          "算法类型": selectedAlgorithmType.value,
          "具体算法": selectedAlgorithm.value
        },
        params: { ...hyperparameters.value }
      }
    }

    const handleRun = () => {
      const config = getConfiguration()
      if (!config) return

      emit('run', config)
    }

    const handleReset = () => {
      emit('reset')
    }

    // 监听算法变化，更新超参数
    watch(selectedAlgorithm, updateHyperparameterForm)

    // 监听配置变化，初始化选择器
    watch(() => props.config, (newConfig) => {
      console.log('ControlPanel收到新配置:', newConfig)
      if (newConfig && newConfig.elements) {
        // 初始化算法类型
        const algorithmTypes = Object.keys(newConfig.elements).filter(key => key && key.includes('算法'))
        console.log('算法类型:', algorithmTypes)
        if (algorithmTypes.length > 0 && !selectedAlgorithmType.value) {
          selectedAlgorithmType.value = algorithmTypes[0]
          console.log('设置算法类型:', selectedAlgorithmType.value)
        }
        
        // 初始化数据集
        const datasets = newConfig.elements.数据集
        if (datasets && datasets.length > 0 && !selectedDataset.value) {
          selectedDataset.value = datasets[0]
        }
        
        // 初始化第一个算法（触发超参数显示）
        if (algorithmTypes.length > 0 && !selectedAlgorithm.value) {
          const firstAlgorithmType = algorithmTypes[0]
          const firstAlgorithms = newConfig.elements[firstAlgorithmType]
          console.log('第一个算法类型:', firstAlgorithmType, '算法列表:', firstAlgorithms)
          if (firstAlgorithms && firstAlgorithms.length > 0) {
            selectedAlgorithm.value = firstAlgorithms[0]
            console.log('设置算法:', selectedAlgorithm.value)
            updateHyperparameterForm()
          }
        }
      }
    }, { immediate: true })


    return {
      selectedAlgorithmType,
      selectedAlgorithm,
      selectedDataset,
      hyperparameters,
      currentAlgorithmOptions,
      currentHyperparameters,
      hasHyperparameters,
      canRun,
      runButtonText,
      updateAlgorithmOptions,
      updateHyperparameterForm,
      handleRun,
      handleReset
    }
  }
}
</script>

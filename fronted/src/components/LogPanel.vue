<template>
  <div class="flex flex-col bg-gray-900/70 rounded-lg p-4 overflow-hidden">
      <h3 class="text-sm font-medium text-gray-300 mb-2 flex items-center">
        实时日志
      </h3>
    <textarea 
      readonly 
      class="custom-textarea flex-1 bg-transparent text-xs font-mono leading-relaxed"
      :value="logText"
    ></textarea>
  </div>
</template>

<script>
import { computed } from 'vue'

export default {
  name: 'LogPanel',
  props: {
    logs: {
      type: Array,
      default: () => []
    }
  },
  setup(props) {
    const logText = computed(() => {
      return props.logs.map(log => {
        const timestamp = log.timestamp || ''
        const type = log.type || ''
        const message = log.message || ''
        return `[${timestamp}] ${type}: ${message}`
      }).join('\n')
    })

    return {
      logText
    }
  }
}
</script>

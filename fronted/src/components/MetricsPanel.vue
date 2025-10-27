<template>
  <div class="flex flex-col bg-gray-900/70 rounded-lg p-4 overflow-hidden">
      <h3 class="text-sm font-medium text-gray-300 mb-2 flex items-center">
        性能指标
      </h3>
    <div class="flex-1 overflow-auto custom-scrollbar">
      <table class="custom-table w-full text-sm">
        <thead>
          <tr>
            <th>指标</th>
            <th>数值</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="(value, metric) in metrics" :key="metric">
            <td>{{ metric }}</td>
            <td>{{ value }}</td>
          </tr>
          <tr v-if="Object.keys(metrics).length === 0">
            <td colspan="2" class="text-center text-gray-500 py-4">
              暂无指标数据
            </td>
          </tr>
        </tbody>
      </table>
    </div>
  </div>
</template>

<script>
export default {
  name: 'MetricsPanel',
  props: {
    metrics: {
      type: Object,
      default: () => ({})
    }
  }
}
</script>

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "backends/vulkan/vk_loader.h"
#include "model/arch_spec.h"
#include "model/weights_loader.h"
#include "util/status.h"

namespace llm {
namespace vk {

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool coherent = false;
    bool device_local = false;
};

struct LinearWeightSlice {
    GpuBuffer weight;
    uint32_t row_offset = 0;
    uint32_t slice_rows = 0;
    VkDescriptorSet desc_set = VK_NULL_HANDLE;
};

struct LinearWeightGpu {
    DType gpu_dtype = DType::FP32;  // INT4_G32, INT8, FP16, or FP32
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    bool has_bias = false;
    GpuBuffer bias;
    std::vector<LinearWeightSlice> slices;
};

struct LayerGpu {
    GpuBuffer attn_norm_w;
    VkDescriptorSet ds_attn_norm = VK_NULL_HANDLE;

    LinearWeightGpu q_w;
    LinearWeightGpu k_w;
    LinearWeightGpu v_w;
    LinearWeightGpu o_w;

    GpuBuffer q_norm_w;
    GpuBuffer k_norm_w;
    VkDescriptorSet ds_q_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_k_norm = VK_NULL_HANDLE;

    VkDescriptorSet ds_rope_kv = VK_NULL_HANDLE;
    VkDescriptorSet ds_gqa = VK_NULL_HANDLE;

    GpuBuffer post_attn_norm_w;
    VkDescriptorSet ds_post_attn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_add_post_attn = VK_NULL_HANDLE;

    GpuBuffer ffn_norm_w;
    VkDescriptorSet ds_ffn_norm = VK_NULL_HANDLE;

    LinearWeightGpu ffn_gate_w;
    LinearWeightGpu ffn_up_w;
    LinearWeightGpu ffn_down_w;
    VkDescriptorSet ds_ffn_act = VK_NULL_HANDLE;

    GpuBuffer post_ffn_norm_w;
    VkDescriptorSet ds_post_ffn_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_add_post_ffn = VK_NULL_HANDLE;
};

// Full on-GPU Vulkan 1.1 Compute Transformer backend.
// Executes all transformer layers + final norm + lm_head in a single vkQueueSubmit per forward pass,
// with on-GPU FP16 KV cache and pre-allocated descriptor sets (zero heap allocs in decode).
class VulkanBackend {
public:
    VulkanBackend() = default;
    ~VulkanBackend();

    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    // Initialize Vulkan device, upload weights, allocate GPU FP16 KV cache & scratch buffers.
    // allow_software_gpu = false under LLM_BACKEND_AUTO (only selects hardware mobile/desktop GPUs);
    // allow_software_gpu = true under explicit LLM_BACKEND_VULKAN (allows Lavapipe/SwiftShader tests).
    Status init(const ArchSpec& spec,
                const WeightsLoader& weights,
                int32_t max_ctx,
                int32_t max_prefill_chunk,
                bool allow_software_gpu);

    void shutdown();

    // Run full transformer forward pass on GPU (single command buffer submit).
    Status forward(const int32_t* token_ids,
                   int32_t seq_len,
                   int32_t pos_offset,
                   float* logits_out);

    int32_t kv_cur_len() const { return kv_cur_len_; }
    void set_kv_cur_len(int32_t len) { kv_cur_len_ = len; }
    void reset_kv() { kv_cur_len_ = 0; }

    const std::string& device_name() const { return device_name_; }
    bool is_uma() const { return is_uma_; }
    size_t kv_bytes() const { return kv_bytes_; }
    size_t weight_bytes() const { return weight_bytes_; }

private:
    struct PipelineEntry {
        VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
        VkPipelineLayout layout = VK_NULL_HANDLE;
        VkPipeline pipeline = VK_NULL_HANDLE;
    };

    Status create_device(bool allow_software_gpu);
    Status create_pipelines();
    Status create_pipeline(const uint32_t* spv_code,
                           size_t spv_size,
                           uint32_t num_storage_bindings,
                           uint32_t push_constant_size,
                           PipelineEntry* out);

    int32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required,
                             VkMemoryPropertyFlags preferred) const;
    Status create_buffer(VkDeviceSize size,
                         VkBufferUsageFlags usage,
                         bool host_visible_needed,
                         GpuBuffer* out);
    void destroy_buffer(GpuBuffer* buf);
    Status upload_to_buffer(GpuBuffer* dst, const void* src, size_t bytes);
    Status upload_fp32_tensor(const TensorView& tv, GpuBuffer* out);
    Status upload_linear_weight(const TensorView& w_tv,
                                const TensorView* b_tv,
                                VkBuffer x_buf,
                                VkBuffer y_buf,
                                LinearWeightGpu* out);
    VkDescriptorSet alloc_and_update_ds(VkDescriptorSetLayout dsl,
                                        const VkBuffer* bufs,
                                        uint32_t count);

    void cmd_barrier();
    void cmd_linear(const LinearWeightGpu& lw,
                    uint32_t seq_len,
                    uint32_t x_offset,
                    bool add_residual);
    void cmd_rmsnorm(VkDescriptorSet ds,
                     uint32_t n_rows,
                     uint32_t dim,
                     uint32_t x_offset,
                     float eps,
                     float weight_offset);
    void cmd_elementwise(VkDescriptorSet ds, uint32_t count, uint32_t mode, float param = 0.0f);

    VkApi api_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t queue_family_ = 0;

    VkPhysicalDeviceProperties dev_props_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};
    std::string device_name_;
    bool is_uma_ = false;
    VkDeviceSize max_ssbo_range_ = 128ull * 1024ull * 1024ull;

    VkCommandPool cmd_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cmd_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool_ = VK_NULL_HANDLE;

    PipelineEntry pipe_q4_;
    PipelineEntry pipe_q8_;
    PipelineEntry pipe_fp16_;
    PipelineEntry pipe_fp32_;
    PipelineEntry pipe_rmsnorm_;
    PipelineEntry pipe_rope_kv_;
    PipelineEntry pipe_gqa_;
    PipelineEntry pipe_elem_;

    ArchSpec spec_{};
    const TensorView* tok_emb_w_ = nullptr;
    int32_t max_ctx_ = 0;
    int32_t max_chunk_ = 0;
    int32_t kv_cur_len_ = 0;
    uint32_t layer_kv_stride_u32_ = 0;
    size_t kv_bytes_ = 0;
    size_t weight_bytes_ = 0;

    // Scratch & I/O GPU buffers
    GpuBuffer buf_dummy_;
    GpuBuffer buf_hidden_;
    GpuBuffer buf_norm_;
    GpuBuffer buf_q_;
    GpuBuffer buf_k_;
    GpuBuffer buf_v_;
    GpuBuffer buf_attn_out_;
    GpuBuffer buf_proj_out_;
    GpuBuffer buf_ffn_gate_;
    GpuBuffer buf_ffn_up_;
    GpuBuffer buf_logits_;
    GpuBuffer buf_k_cache_;
    GpuBuffer buf_v_cache_;
    GpuBuffer buf_inv_freq_global_;
    GpuBuffer buf_inv_freq_local_;

    // Layer weights & descriptor sets
    std::vector<LayerGpu> layers_;
    GpuBuffer final_norm_w_;
    VkDescriptorSet ds_final_norm_ = VK_NULL_HANDLE;
    LinearWeightGpu lm_head_w_;
    VkDescriptorSet ds_final_softcap_ = VK_NULL_HANDLE;
};

}  // namespace vk
}  // namespace llm

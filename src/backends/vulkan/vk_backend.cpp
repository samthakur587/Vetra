#include "backends/vulkan/vk_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "backends/vulkan/spv_shaders.h"
#include "model/decoder.h"
#include "ops/ops.h"
#include "ops/quant_types.h"
#include "util/logging.h"

namespace llm {
namespace vk {

namespace {

struct MatvecPC {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t row_offset;
    uint32_t slice_rows;
    uint32_t x_offset;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t reserved;
};
static_assert(sizeof(MatvecPC) == 32, "MatvecPC size mismatch");

struct RmsNormPC {
    uint32_t dim;
    uint32_t x_offset;
    float eps;
    float weight_offset;
};
static_assert(sizeof(RmsNormPC) == 16, "RmsNormPC size mismatch");

struct RopeKvPC {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t pos_offset;
    uint32_t layer_kv_stride_u32;
    uint32_t layer;
    uint32_t interleaved;
};
static_assert(sizeof(RopeKvPC) == 32, "RopeKvPC size mismatch");

struct GqaPC {
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t pos_offset;
    uint32_t layer_kv_stride_u32;
    uint32_t layer;
    uint32_t sliding_window;
    float attn_scale;
    float logit_softcap;
};
static_assert(sizeof(GqaPC) == 36, "GqaPC size mismatch");

struct ElemPC {
    uint32_t count;
    uint32_t mode;
    float param;
};
static_assert(sizeof(ElemPC) == 12, "ElemPC size mismatch");

const TensorView* req_tensor(const WeightsLoader& w, const std::string& name, Status* err) {
    const TensorView* tv = w.find_tensor(name);
    if (!tv && err && err->ok()) {
        *err = Status::Error(LLM_ERR_FORMAT, "vulkan: missing required tensor: " + name);
    }
    return tv;
}

uint32_t gated_act_mode(Activation act) {
    return (act == Activation::SiLU) ? 0u : 1u;
}

uint32_t unary_act_mode(Activation act) {
    switch (act) {
        case Activation::SiLU:
            return 4u;
        case Activation::ReLU:
            return 6u;
        case Activation::GELU:
        case Activation::GELU_Tanh:
        default:
            return 5u;
    }
}

}  // namespace

VulkanBackend::~VulkanBackend() {
    shutdown();
}

void VulkanBackend::destroy_buffer(GpuBuffer* buf) {
    if (!buf) return;
    if (device_ != VK_NULL_HANDLE) {
        if (buf->mapped && buf->memory != VK_NULL_HANDLE) {
            api_.vkUnmapMemory(device_, buf->memory);
        }
        if (buf->buffer != VK_NULL_HANDLE) {
            api_.vkDestroyBuffer(device_, buf->buffer, nullptr);
        }
        if (buf->memory != VK_NULL_HANDLE) {
            api_.vkFreeMemory(device_, buf->memory, nullptr);
        }
    }
    *buf = GpuBuffer{};
}

void VulkanBackend::shutdown() {
    if (device_ != VK_NULL_HANDLE && api_.vkDeviceWaitIdle) {
        api_.vkDeviceWaitIdle(device_);
    }

    auto destroy_linear = [&](LinearWeightGpu& lw) {
        destroy_buffer(&lw.bias);
        for (auto& sl : lw.slices) {
            destroy_buffer(&sl.weight);
        }
        lw.slices.clear();
    };

    for (auto& l : layers_) {
        destroy_buffer(&l.attn_norm_w);
        destroy_linear(l.q_w);
        destroy_linear(l.k_w);
        destroy_linear(l.v_w);
        destroy_linear(l.o_w);
        destroy_buffer(&l.q_norm_w);
        destroy_buffer(&l.k_norm_w);
        destroy_buffer(&l.post_attn_norm_w);
        destroy_buffer(&l.ffn_norm_w);
        destroy_linear(l.ffn_gate_w);
        destroy_linear(l.ffn_up_w);
        destroy_linear(l.ffn_down_w);
        destroy_buffer(&l.post_ffn_norm_w);
    }
    layers_.clear();

    destroy_buffer(&final_norm_w_);
    destroy_linear(lm_head_w_);

    destroy_buffer(&buf_dummy_);
    destroy_buffer(&buf_hidden_);
    destroy_buffer(&buf_norm_);
    destroy_buffer(&buf_q_);
    destroy_buffer(&buf_k_);
    destroy_buffer(&buf_v_);
    destroy_buffer(&buf_attn_out_);
    destroy_buffer(&buf_proj_out_);
    destroy_buffer(&buf_ffn_gate_);
    destroy_buffer(&buf_ffn_up_);
    destroy_buffer(&buf_logits_);
    destroy_buffer(&buf_k_cache_);
    destroy_buffer(&buf_v_cache_);
    destroy_buffer(&buf_inv_freq_global_);
    destroy_buffer(&buf_inv_freq_local_);

    auto destroy_pipe = [&](PipelineEntry& p) {
        if (device_ != VK_NULL_HANDLE) {
            if (p.pipeline != VK_NULL_HANDLE) api_.vkDestroyPipeline(device_, p.pipeline, nullptr);
            if (p.layout != VK_NULL_HANDLE) api_.vkDestroyPipelineLayout(device_, p.layout, nullptr);
            if (p.dsl != VK_NULL_HANDLE) api_.vkDestroyDescriptorSetLayout(device_, p.dsl, nullptr);
        }
        p = PipelineEntry{};
    };

    destroy_pipe(pipe_q4_);
    destroy_pipe(pipe_q8_);
    destroy_pipe(pipe_fp16_);
    destroy_pipe(pipe_fp32_);
    destroy_pipe(pipe_rmsnorm_);
    destroy_pipe(pipe_rope_kv_);
    destroy_pipe(pipe_gqa_);
    destroy_pipe(pipe_elem_);

    if (device_ != VK_NULL_HANDLE) {
        if (fence_ != VK_NULL_HANDLE) api_.vkDestroyFence(device_, fence_, nullptr);
        if (desc_pool_ != VK_NULL_HANDLE) api_.vkDestroyDescriptorPool(device_, desc_pool_, nullptr);
        if (cmd_pool_ != VK_NULL_HANDLE) api_.vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        api_.vkDestroyDevice(device_, nullptr);
    }
    fence_ = VK_NULL_HANDLE;
    desc_pool_ = VK_NULL_HANDLE;
    cmd_pool_ = VK_NULL_HANDLE;
    cmd_ = VK_NULL_HANDLE;
    upload_cmd_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
    queue_ = VK_NULL_HANDLE;
    phys_dev_ = VK_NULL_HANDLE;

    if (instance_ != VK_NULL_HANDLE && api_.vkDestroyInstance) {
        api_.vkDestroyInstance(instance_, nullptr);
    }
    instance_ = VK_NULL_HANDLE;
    api_.unload();
    kv_cur_len_ = 0;
    kv_bytes_ = 0;
    weight_bytes_ = 0;
}

Status VulkanBackend::create_device(bool allow_software_gpu) {
    if (!api_.load_library()) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: libvulkan not found");
    }

    uint32_t api_version = VK_API_VERSION_1_0;
    if (api_.vkEnumerateInstanceVersion) {
        api_.vkEnumerateInstanceVersion(&api_version);
    }
    if (VK_VERSION_MAJOR(api_version) < 1 ||
        (VK_VERSION_MAJOR(api_version) == 1 && VK_VERSION_MINOR(api_version) < 1)) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: Vulkan 1.1+ required");
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "MEngine";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.pEngineName = "MEngine";
    app_info.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    app_info.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    if (api_.vkCreateInstance(&inst_ci, nullptr, &instance_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: vkCreateInstance failed");
    }
    if (!api_.load_instance_procs(instance_)) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: failed to load instance procs");
    }

    uint32_t dev_count = 0;
    if (api_.vkEnumeratePhysicalDevices(instance_, &dev_count, nullptr) != VK_SUCCESS ||
        dev_count == 0) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: no physical devices found");
    }
    std::vector<VkPhysicalDevice> devs(dev_count);
    if (api_.vkEnumeratePhysicalDevices(instance_, &dev_count, devs.data()) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: enumerate physical devices failed");
    }

    // Score physical devices: prefer hardware GPU (Integrated on mobile / Discrete on desktop).
    int best_score = -1;
    VkPhysicalDevice best_dev = VK_NULL_HANDLE;
    uint32_t best_qf = 0;

    for (VkPhysicalDevice pd : devs) {
        VkPhysicalDeviceProperties props{};
        api_.vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_1) continue;

        uint32_t qf_count = 0;
        api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qf_count);
        api_.vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());

        int32_t compute_qf = -1;
        for (uint32_t i = 0; i < qf_count; ++i) {
            if (qfs[i].queueCount > 0 && (qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
                // Prefer dedicated compute queue if available, else first compute-capable queue.
                if (compute_qf < 0 || !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
                    compute_qf = static_cast<int32_t>(i);
                }
            }
        }
        if (compute_qf < 0) continue;

        int score = -1;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            score = 300;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            score = 250;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) {
            score = 100;
        } else if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) {
            score = allow_software_gpu ? 50 : -1;
        } else {
            score = allow_software_gpu ? 10 : -1;
        }

        if (score > best_score) {
            best_score = score;
            best_dev = pd;
            best_qf = static_cast<uint32_t>(compute_qf);
        }
    }

    if (best_dev == VK_NULL_HANDLE) {
        return Status::Error(LLM_ERR_UNSUPPORTED,
                             "vulkan: no suitable hardware Vulkan 1.1 compute GPU found");
    }

    phys_dev_ = best_dev;
    queue_family_ = best_qf;
    api_.vkGetPhysicalDeviceProperties(phys_dev_, &dev_props_);
    api_.vkGetPhysicalDeviceMemoryProperties(phys_dev_, &mem_props_);
    device_name_ = dev_props_.deviceName;
    max_ssbo_range_ = dev_props_.limits.maxStorageBufferRange;
    if (max_ssbo_range_ < 16ull * 1024ull * 1024ull) {
        max_ssbo_range_ = 16ull * 1024ull * 1024ull;
    }

    // Check if device has DEVICE_LOCAL | HOST_VISIBLE memory (mobile UMA).
    is_uma_ = false;
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags flags = mem_props_.memoryTypes[i].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            is_uma_ = true;
            break;
        }
    }

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &priority;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;

    if (api_.vkCreateDevice(phys_dev_, &dci, nullptr, &device_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: vkCreateDevice failed");
    }
    if (!api_.load_device_procs(device_)) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: failed to load device procs");
    }

    api_.vkGetDeviceQueue(device_, queue_family_, 0, &queue_);

    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = queue_family_;
    if (api_.vkCreateCommandPool(device_, &cpci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateCommandPool failed");
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cmd_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2;
    VkCommandBuffer cbs[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (api_.vkAllocateCommandBuffers(device_, &cbai, cbs) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkAllocateCommandBuffers failed");
    }
    cmd_ = cbs[0];
    upload_cmd_ = cbs[1];

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (api_.vkCreateFence(device_, &fci, nullptr, &fence_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateFence failed");
    }

    return Status::Ok();
}

int32_t VulkanBackend::find_memory_type(uint32_t type_bits,
                                        VkMemoryPropertyFlags required,
                                        VkMemoryPropertyFlags preferred) const {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mem_props_.memoryTypes[i].propertyFlags & (required | preferred)) ==
                (required | preferred)) {
            return static_cast<int32_t>(i);
        }
    }
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mem_props_.memoryTypes[i].propertyFlags & required) == required) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

Status VulkanBackend::create_buffer(VkDeviceSize size,
                                    VkBufferUsageFlags usage,
                                    bool host_visible_needed,
                                    GpuBuffer* out) {
    if (size == 0) size = 16;
    // Align buffer size up to 16 bytes for clean vec4/uint shader accesses.
    size = (size + 15ull) & ~15ull;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (api_.vkCreateBuffer(device_, &bci, nullptr, &out->buffer) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_OOM, "vulkan: vkCreateBuffer failed");
    }

    VkMemoryRequirements req{};
    api_.vkGetBufferMemoryRequirements(device_, out->buffer, &req);

    int32_t mem_idx = -1;
    if (host_visible_needed) {
        mem_idx = find_memory_type(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mem_idx < 0) {
            mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT,
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        }
    } else {
        // Prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (mobile UMA zero-staging),
        // fallback to pure DEVICE_LOCAL (discrete GPU).
        mem_idx = find_memory_type(
            req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (mem_idx < 0) {
            mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        }
        if (mem_idx < 0) {
            mem_idx = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);
        }
    }
    if (mem_idx < 0) {
        destroy_buffer(out);
        return Status::Error(LLM_ERR_OOM, "vulkan: no compatible memory type");
    }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = static_cast<uint32_t>(mem_idx);

    if (api_.vkAllocateMemory(device_, &mai, nullptr, &out->memory) != VK_SUCCESS) {
        destroy_buffer(out);
        return Status::Error(LLM_ERR_OOM, "vulkan: vkAllocateMemory failed");
    }

    if (api_.vkBindBufferMemory(device_, out->buffer, out->memory, 0) != VK_SUCCESS) {
        destroy_buffer(out);
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkBindBufferMemory failed");
    }

    out->size = size;
    VkMemoryPropertyFlags flags = mem_props_.memoryTypes[mem_idx].propertyFlags;
    out->coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    out->device_local = (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;

    if (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        if (api_.vkMapMemory(device_, out->memory, 0, VK_WHOLE_SIZE, 0, &out->mapped) !=
            VK_SUCCESS) {
            destroy_buffer(out);
            return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkMapMemory failed");
        }
    }

    return Status::Ok();
}

Status VulkanBackend::upload_to_buffer(GpuBuffer* dst, const void* src, size_t bytes) {
    if (!dst || !src || bytes == 0) return Status::Ok();

    if (dst->mapped) {
        std::memcpy(dst->mapped, src, bytes);
        if (!dst->coherent) {
            VkMappedMemoryRange range{};
            range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
            range.memory = dst->memory;
            range.offset = 0;
            range.size = VK_WHOLE_SIZE;
            api_.vkFlushMappedMemoryRanges(device_, 1, &range);
        }
        return Status::Ok();
    }

    // Discrete GPU staging upload path
    GpuBuffer stage{};
    Status st = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                              /*host_visible_needed=*/true, &stage);
    if (!st.ok()) return st;

    std::memcpy(stage.mapped, src, bytes);
    if (!stage.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = stage.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        api_.vkFlushMappedMemoryRanges(device_, 1, &range);
    }

    api_.vkResetCommandBuffer(upload_cmd_, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    api_.vkBeginCommandBuffer(upload_cmd_, &bi);

    VkBufferCopy region{};
    region.srcOffset = 0;
    region.dstOffset = 0;
    region.size = bytes;
    api_.vkCmdCopyBuffer(upload_cmd_, stage.buffer, dst->buffer, 1, &region);
    api_.vkEndCommandBuffer(upload_cmd_);

    api_.vkResetFences(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &upload_cmd_;
    if (api_.vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) {
        destroy_buffer(&stage);
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: staging upload submit failed");
    }
    api_.vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX);
    destroy_buffer(&stage);
    return Status::Ok();
}

Status VulkanBackend::upload_fp32_tensor(const TensorView& tv, GpuBuffer* out) {
    const size_t n = tv.numel();
    std::vector<float> tmp(n);
    if (tv.dtype == DType::FP32) {
        std::memcpy(tmp.data(), tv.data, n * sizeof(float));
    } else if (tv.dtype == DType::FP16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = ops::fp16_to_fp32(src[i]);
    } else if (tv.dtype == DType::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = ops::bf16_to_fp32(src[i]);
    } else {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: unsupported norm/bias dtype");
    }

    const size_t bytes = n * sizeof(float);
    Status st = create_buffer(
        bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        /*host_visible_needed=*/false, out);
    if (!st.ok()) return st;
    st = upload_to_buffer(out, tmp.data(), bytes);
    if (st.ok()) weight_bytes_ += bytes;
    return st;
}

Status VulkanBackend::create_pipeline(const uint32_t* spv_code,
                                      size_t spv_size,
                                      uint32_t num_storage_bindings,
                                      uint32_t push_constant_size,
                                      PipelineEntry* out) {
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_size;
    smci.pCode = spv_code;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (api_.vkCreateShaderModule(device_, &smci, nullptr, &mod) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateShaderModule failed");
    }

    std::vector<VkDescriptorSetLayoutBinding> bindings(num_storage_bindings);
    for (uint32_t i = 0; i < num_storage_bindings; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = num_storage_bindings;
    dslci.pBindings = bindings.data();
    if (api_.vkCreateDescriptorSetLayout(device_, &dslci, nullptr, &out->dsl) != VK_SUCCESS) {
        api_.vkDestroyShaderModule(device_, mod, nullptr);
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateDescriptorSetLayout failed");
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcr.offset = 0;
    pcr.size = push_constant_size;

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &out->dsl;
    plci.pushConstantRangeCount = (push_constant_size > 0) ? 1u : 0u;
    plci.pPushConstantRanges = (push_constant_size > 0) ? &pcr : nullptr;
    if (api_.vkCreatePipelineLayout(device_, &plci, nullptr, &out->layout) != VK_SUCCESS) {
        api_.vkDestroyShaderModule(device_, mod, nullptr);
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreatePipelineLayout failed");
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.layout = out->layout;

    VkResult res = api_.vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &cpci, nullptr,
                                                 &out->pipeline);
    api_.vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateComputePipelines failed");
    }
    return Status::Ok();
}

Status VulkanBackend::create_pipelines() {
    Status st = create_pipeline(vk_spv::k_q4_matvec_spv, vk_spv::k_q4_matvec_spv_size, 4,
                                sizeof(MatvecPC), &pipe_q4_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_q8_matvec_spv, vk_spv::k_q8_matvec_spv_size, 4,
                         sizeof(MatvecPC), &pipe_q8_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_fp16_matvec_spv, vk_spv::k_fp16_matvec_spv_size, 4,
                         sizeof(MatvecPC), &pipe_fp16_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_fp32_matvec_spv, vk_spv::k_fp32_matvec_spv_size, 4,
                         sizeof(MatvecPC), &pipe_fp32_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_rmsnorm_spv, vk_spv::k_rmsnorm_spv_size, 3,
                         sizeof(RmsNormPC), &pipe_rmsnorm_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_rope_kv_write_spv, vk_spv::k_rope_kv_write_spv_size, 6,
                         sizeof(RopeKvPC), &pipe_rope_kv_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_gqa_attention_spv, vk_spv::k_gqa_attention_spv_size, 4,
                         sizeof(GqaPC), &pipe_gqa_);
    if (!st.ok()) return st;
    st = create_pipeline(vk_spv::k_elementwise_spv, vk_spv::k_elementwise_spv_size, 2,
                         sizeof(ElemPC), &pipe_elem_);
    return st;
}

VkDescriptorSet VulkanBackend::alloc_and_update_ds(VkDescriptorSetLayout dsl,
                                                   const VkBuffer* bufs,
                                                   uint32_t count) {
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = desc_pool_;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &dsl;

    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (api_.vkAllocateDescriptorSets(device_, &dsai, &ds) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    VkDescriptorBufferInfo infos[8];
    VkWriteDescriptorSet writes[8];
    for (uint32_t i = 0; i < count; ++i) {
        infos[i] = VkDescriptorBufferInfo{bufs[i], 0, VK_WHOLE_SIZE};
        writes[i] = VkWriteDescriptorSet{};
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    api_.vkUpdateDescriptorSets(device_, count, writes, 0, nullptr);
    return ds;
}

Status VulkanBackend::upload_linear_weight(const TensorView& w_tv,
                                           const TensorView* b_tv,
                                           VkBuffer x_buf,
                                           VkBuffer y_buf,
                                           LinearWeightGpu* out) {
    if (w_tv.ndim != 2) {
        return Status::Error(LLM_ERR_FORMAT, "vulkan: linear weight must be 2D");
    }
    const uint32_t out_dim = static_cast<uint32_t>(w_tv.shape[0]);
    const uint32_t in_dim = static_cast<uint32_t>(w_tv.shape[1]);
    out->in_dim = in_dim;
    out->out_dim = out_dim;
    out->has_bias = (b_tv != nullptr);

    if (b_tv) {
        Status st = upload_fp32_tensor(*b_tv, &out->bias);
        if (!st.ok()) return st;
    }
    VkBuffer bias_buf = b_tv ? out->bias.buffer : buf_dummy_.buffer;

    // Determine GPU storage dtype & bytes per 4 rows (for safe maxStorageBufferRange slicing).
    DType gpu_dt = w_tv.dtype;
    if (gpu_dt == DType::BF16) gpu_dt = DType::FP32;
    out->gpu_dtype = gpu_dt;

    const VkDeviceSize slice_cap = std::min<VkDeviceSize>(max_ssbo_range_, 128ull * 1024ull * 1024ull);
    VkDeviceSize bytes_per_4rows = 0;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;

    if (gpu_dt == DType::INT4_G32) {
        if (in_dim % kQuantGroupSize != 0) {
            return Status::Error(LLM_ERR_FORMAT, "vulkan: INT4 in_dim must be multiple of 32");
        }
        bytes_per_4rows = static_cast<VkDeviceSize>(in_dim / kQuantGroupSize) * sizeof(Q4Block4x32);
        dsl = pipe_q4_.dsl;
    } else if (gpu_dt == DType::INT8) {
        if (in_dim % kQuantGroupSize != 0) {
            return Status::Error(LLM_ERR_FORMAT, "vulkan: INT8 in_dim must be multiple of 32");
        }
        // 36 bytes (9 uint32s) per 32-element group on GPU for 100% 32-bit alignment
        bytes_per_4rows = 4ull * static_cast<VkDeviceSize>(in_dim / kQuantGroupSize) * 36ull;
        dsl = pipe_q8_.dsl;
    } else if (gpu_dt == DType::FP16) {
        if (in_dim % 2 != 0) {
            return Status::Error(LLM_ERR_FORMAT, "vulkan: FP16 in_dim must be even");
        }
        bytes_per_4rows = 4ull * static_cast<VkDeviceSize>(in_dim) * 2ull;
        dsl = pipe_fp16_.dsl;
    } else if (gpu_dt == DType::FP32) {
        bytes_per_4rows = 4ull * static_cast<VkDeviceSize>(in_dim) * 4ull;
        dsl = pipe_fp32_.dsl;
    } else {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: unsupported linear weight dtype");
    }

    uint32_t max_rows_per_slice =
        static_cast<uint32_t>(std::max<VkDeviceSize>(1ull, slice_cap / bytes_per_4rows)) * 4u;
    if (max_rows_per_slice > out_dim) max_rows_per_slice = out_dim;

    out->slices.clear();
    for (uint32_t r0 = 0; r0 < out_dim; r0 += max_rows_per_slice) {
        const uint32_t s_rows = std::min(max_rows_per_slice, out_dim - r0);
        LinearWeightSlice sl{};
        sl.row_offset = r0;
        sl.slice_rows = s_rows;

        if (gpu_dt == DType::INT4_G32) {
            const uint32_t rb0 = r0 / 4u;
            const uint32_t rbs = (s_rows + 3u) / 4u;
            const size_t n_groups = static_cast<size_t>(in_dim / kQuantGroupSize);
            const size_t byte_off = static_cast<size_t>(rb0) * n_groups * sizeof(Q4Block4x32);
            const size_t byte_len = static_cast<size_t>(rbs) * n_groups * sizeof(Q4Block4x32);

            Status st = create_buffer(
                byte_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                /*host_visible_needed=*/false, &sl.weight);
            if (!st.ok()) return st;
            st = upload_to_buffer(&sl.weight, w_tv.data + byte_off, byte_len);
            if (!st.ok()) return st;
            weight_bytes_ += byte_len;
        } else if (gpu_dt == DType::INT8) {
            const size_t n_groups = static_cast<size_t>(in_dim / kQuantGroupSize);
            const auto* src_blks = reinterpret_cast<const Q8Block1x32*>(w_tv.data) +
                                   static_cast<size_t>(r0) * n_groups;
            const size_t total_blks = static_cast<size_t>(s_rows) * n_groups;
            std::vector<uint32_t> packed(total_blks * 9u);
            for (size_t i = 0; i < total_blks; ++i) {
                float sc = ops::fp16_to_fp32(src_blks[i].scale);
                uint32_t sc_bits = 0;
                std::memcpy(&sc_bits, &sc, 4);
                packed[i * 9u + 0u] = sc_bits;
                std::memcpy(&packed[i * 9u + 1u], src_blks[i].qs, 32);
            }
            const size_t byte_len = packed.size() * sizeof(uint32_t);
            Status st = create_buffer(
                byte_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                /*host_visible_needed=*/false, &sl.weight);
            if (!st.ok()) return st;
            st = upload_to_buffer(&sl.weight, packed.data(), byte_len);
            if (!st.ok()) return st;
            weight_bytes_ += byte_len;
        } else if (gpu_dt == DType::FP16) {
            const size_t byte_off = static_cast<size_t>(r0) * static_cast<size_t>(in_dim) * 2u;
            const size_t byte_len = static_cast<size_t>(s_rows) * static_cast<size_t>(in_dim) * 2u;
            Status st = create_buffer(
                byte_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                /*host_visible_needed=*/false, &sl.weight);
            if (!st.ok()) return st;
            st = upload_to_buffer(&sl.weight, w_tv.data + byte_off, byte_len);
            if (!st.ok()) return st;
            weight_bytes_ += byte_len;
        } else {
            // FP32 (or BF16 widened to FP32)
            const size_t count = static_cast<size_t>(s_rows) * static_cast<size_t>(in_dim);
            const size_t byte_len = count * sizeof(float);
            Status st = create_buffer(
                byte_len, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                /*host_visible_needed=*/false, &sl.weight);
            if (!st.ok()) return st;
            if (w_tv.dtype == DType::FP32) {
                const size_t byte_off =
                    static_cast<size_t>(r0) * static_cast<size_t>(in_dim) * sizeof(float);
                st = upload_to_buffer(&sl.weight, w_tv.data + byte_off, byte_len);
            } else {
                const auto* src = reinterpret_cast<const uint16_t*>(w_tv.data) +
                                  static_cast<size_t>(r0) * static_cast<size_t>(in_dim);
                std::vector<float> tmp(count);
                for (size_t i = 0; i < count; ++i) tmp[i] = ops::bf16_to_fp32(src[i]);
                st = upload_to_buffer(&sl.weight, tmp.data(), byte_len);
            }
            if (!st.ok()) return st;
            weight_bytes_ += byte_len;
        }

        VkBuffer bufs[4] = {x_buf, sl.weight.buffer, bias_buf, y_buf};
        sl.desc_set = alloc_and_update_ds(dsl, bufs, 4);
        if (sl.desc_set == VK_NULL_HANDLE) {
            return Status::Error(LLM_ERR_INTERNAL, "vulkan: descriptor set alloc failed");
        }
        out->slices.push_back(sl);
    }

    return Status::Ok();
}

Status VulkanBackend::init(const ArchSpec& spec,
                           const WeightsLoader& weights,
                           int32_t max_ctx,
                           int32_t max_prefill_chunk,
                           bool allow_software_gpu) {
    shutdown();

    if (spec.norm_type != NormType::RMSNorm) {
        return Status::Error(LLM_ERR_UNSUPPORTED, "vulkan: only RMSNorm architectures supported");
    }
    if (spec.head_dim <= 0 || spec.head_dim > 256 || (spec.head_dim & 1) != 0) {
        return Status::Error(LLM_ERR_UNSUPPORTED,
                             "vulkan: head_dim must be even and <= 256");
    }

    spec_ = spec;
    max_ctx_ = max_ctx;
    max_chunk_ = std::max(1, max_prefill_chunk);

    Status st = create_device(allow_software_gpu);
    if (!st.ok()) {
        shutdown();
        return st;
    }

    st = create_pipelines();
    if (!st.ok()) {
        shutdown();
        return st;
    }

    // Create descriptor pool sized generously for all layers + sliced lm_head.
    const uint32_t max_sets = static_cast<uint32_t>(spec_.n_layers) * 28u + 128u;
    VkDescriptorPoolSize pool_size{};
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = max_sets * 6u;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &pool_size;
    if (api_.vkCreateDescriptorPool(device_, &dpci, nullptr, &desc_pool_) != VK_SUCCESS) {
        shutdown();
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkCreateDescriptorPool failed");
    }

    // Resolve core tensors
    tok_emb_w_ = req_tensor(weights, "tok_emb.weight", &st);
    const TensorView* final_norm_tv = req_tensor(weights, "final_norm.weight", &st);
    const TensorView* lm_head_tv =
        spec_.tie_word_embeddings ? tok_emb_w_ : req_tensor(weights, "lm_head.weight", &st);
    if (!st.ok()) {
        shutdown();
        return st;
    }

    // Allocate scratch & I/O buffers
    const size_t s = static_cast<size_t>(max_chunk_);
    const size_t h = static_cast<size_t>(spec_.hidden_size);
    const size_t q_dim = static_cast<size_t>(spec_.n_heads) * static_cast<size_t>(spec_.head_dim);
    const size_t kv_dim =
        static_cast<size_t>(spec_.n_kv_heads) * static_cast<size_t>(spec_.head_dim);
    const size_t inter = static_cast<size_t>(spec_.intermediate_size);

    const VkBufferUsageFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    const VkBufferUsageFlags ssbo_io =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    auto mk_scratch = [&](size_t bytes, VkBufferUsageFlags u, bool host_vis, GpuBuffer* b) {
        return create_buffer(bytes, u, host_vis, b);
    };

    if (!(st = mk_scratch(16, ssbo, false, &buf_dummy_)).ok() ||
        !(st = mk_scratch(s * h * sizeof(float), ssbo_io, /*host_vis=*/true, &buf_hidden_)).ok() ||
        !(st = mk_scratch(s * h * sizeof(float), ssbo, false, &buf_norm_)).ok() ||
        !(st = mk_scratch(s * q_dim * sizeof(float), ssbo, false, &buf_q_)).ok() ||
        !(st = mk_scratch(s * kv_dim * sizeof(float), ssbo, false, &buf_k_)).ok() ||
        !(st = mk_scratch(s * kv_dim * sizeof(float), ssbo, false, &buf_v_)).ok() ||
        !(st = mk_scratch(s * q_dim * sizeof(float), ssbo, false, &buf_attn_out_)).ok() ||
        !(st = mk_scratch(s * h * sizeof(float), ssbo, false, &buf_proj_out_)).ok() ||
        !(st = mk_scratch(s * inter * sizeof(float), ssbo, false, &buf_ffn_gate_)).ok() ||
        !(st = mk_scratch(s * inter * sizeof(float), ssbo, false, &buf_ffn_up_)).ok() ||
        !(st = mk_scratch(static_cast<size_t>(spec_.vocab_size) * sizeof(float), ssbo_io,
                          /*host_vis=*/true, &buf_logits_))
             .ok()) {
        shutdown();
        return st;
    }

    // Allocate GPU FP16 KV cache (stored as uint32 pairs: 2 bytes/elem)
    const size_t half_hd = static_cast<size_t>(spec_.head_dim / 2);
    layer_kv_stride_u32_ = static_cast<uint32_t>(
        static_cast<size_t>(max_ctx_) * static_cast<size_t>(spec_.n_kv_heads) * half_hd);
    const size_t single_kv_bytes =
        static_cast<size_t>(spec_.n_layers) * static_cast<size_t>(layer_kv_stride_u32_) * 4u;
    if (single_kv_bytes > max_ssbo_range_) {
        shutdown();
        return Status::Error(LLM_ERR_OOM, "vulkan: KV cache exceeds maxStorageBufferRange");
    }
    if (!(st = mk_scratch(single_kv_bytes, ssbo, false, &buf_k_cache_)).ok() ||
        !(st = mk_scratch(single_kv_bytes, ssbo, false, &buf_v_cache_)).ok()) {
        shutdown();
        return st;
    }
    kv_bytes_ = single_kv_bytes * 2u;

    // Upload precomputed RoPE inv_freq tables (FP32)
    auto upload_inv_freq = [&](double theta, GpuBuffer* out) -> Status {
        std::vector<double> inv_d;
        Decoder::precompute_inv_freq(spec_, theta, &inv_d);
        std::vector<float> inv_f(inv_d.size());
        for (size_t i = 0; i < inv_d.size(); ++i) inv_f[i] = static_cast<float>(inv_d[i]);
        size_t bytes = std::max<size_t>(16, inv_f.size() * sizeof(float));
        Status s0 = create_buffer(
            bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false,
            out);
        if (!s0.ok()) return s0;
        if (!inv_f.empty()) {
            return upload_to_buffer(out, inv_f.data(), inv_f.size() * sizeof(float));
        }
        return Status::Ok();
    };
    if (!(st = upload_inv_freq(spec_.rope_theta_global, &buf_inv_freq_global_)).ok()) {
        shutdown();
        return st;
    }
    double local_theta =
        (spec_.rope_theta_local > 0.0) ? spec_.rope_theta_local : spec_.rope_theta_global;
    if (!(st = upload_inv_freq(local_theta, &buf_inv_freq_local_)).ok()) {
        shutdown();
        return st;
    }

    // Upload all layer weights & prebuild descriptor sets
    layers_.resize(static_cast<size_t>(spec_.n_layers));
    for (int32_t i = 0; i < spec_.n_layers; ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        LayerGpu& lg = layers_[static_cast<size_t>(i)];

        const TensorView* attn_norm = req_tensor(weights, p + "attn_norm.weight", &st);
        const TensorView* q_w = req_tensor(weights, p + "attn.q.weight", &st);
        const TensorView* k_w = req_tensor(weights, p + "attn.k.weight", &st);
        const TensorView* v_w = req_tensor(weights, p + "attn.v.weight", &st);
        const TensorView* o_w = req_tensor(weights, p + "attn.o.weight", &st);
        const TensorView* ffn_norm = req_tensor(weights, p + "ffn_norm.weight", &st);
        const TensorView* ffn_up = req_tensor(weights, p + "ffn.up.weight", &st);
        const TensorView* ffn_down = req_tensor(weights, p + "ffn.down.weight", &st);

        const TensorView* q_b = spec_.qkv_bias ? req_tensor(weights, p + "attn.q.bias", &st) : nullptr;
        const TensorView* k_b = spec_.qkv_bias ? req_tensor(weights, p + "attn.k.bias", &st) : nullptr;
        const TensorView* v_b = spec_.qkv_bias ? req_tensor(weights, p + "attn.v.bias", &st) : nullptr;
        const TensorView* o_b = spec_.o_bias ? req_tensor(weights, p + "attn.o.bias", &st) : nullptr;

        const bool gated_ffn =
            (spec_.ffn_kind == FfnKind::SwiGLU || spec_.ffn_kind == FfnKind::GeGLU);
        const TensorView* ffn_gate =
            gated_ffn ? req_tensor(weights, p + "ffn.gate.weight", &st) : nullptr;
        const TensorView* ffn_gate_b =
            (gated_ffn && spec_.ffn_bias) ? req_tensor(weights, p + "ffn.gate.bias", &st) : nullptr;
        const TensorView* ffn_up_b =
            spec_.ffn_bias ? req_tensor(weights, p + "ffn.up.bias", &st) : nullptr;
        const TensorView* ffn_down_b =
            spec_.ffn_bias ? req_tensor(weights, p + "ffn.down.bias", &st) : nullptr;

        if (!st.ok()) {
            shutdown();
            return st;
        }

        if (!(st = upload_fp32_tensor(*attn_norm, &lg.attn_norm_w)).ok()) {
            shutdown();
            return st;
        }
        VkBuffer an_bufs[3] = {buf_hidden_.buffer, lg.attn_norm_w.buffer, buf_norm_.buffer};
        lg.ds_attn_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, an_bufs, 3);

        if (!(st = upload_linear_weight(*q_w, q_b, buf_norm_.buffer, buf_q_.buffer, &lg.q_w)).ok() ||
            !(st = upload_linear_weight(*k_w, k_b, buf_norm_.buffer, buf_k_.buffer, &lg.k_w)).ok() ||
            !(st = upload_linear_weight(*v_w, v_b, buf_norm_.buffer, buf_v_.buffer, &lg.v_w)).ok()) {
            shutdown();
            return st;
        }

        if (spec_.qk_norm) {
            const TensorView* qn = req_tensor(weights, p + "attn.q_norm.weight", &st);
            const TensorView* kn = req_tensor(weights, p + "attn.k_norm.weight", &st);
            if (!st.ok() || !(st = upload_fp32_tensor(*qn, &lg.q_norm_w)).ok() ||
                !(st = upload_fp32_tensor(*kn, &lg.k_norm_w)).ok()) {
                shutdown();
                return st;
            }
            VkBuffer qn_b[3] = {buf_q_.buffer, lg.q_norm_w.buffer, buf_q_.buffer};
            VkBuffer kn_b[3] = {buf_k_.buffer, lg.k_norm_w.buffer, buf_k_.buffer};
            lg.ds_q_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, qn_b, 3);
            lg.ds_k_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, kn_b, 3);
        }

        const bool is_local =
            (static_cast<size_t>(i) < spec_.layer_types.size() &&
             spec_.layer_types[static_cast<size_t>(i)] == LayerType::Local);
        VkBuffer inv_buf = is_local ? buf_inv_freq_local_.buffer : buf_inv_freq_global_.buffer;
        VkBuffer rk_bufs[6] = {buf_q_.buffer,      buf_k_.buffer,       buf_v_.buffer,
                               inv_buf,            buf_k_cache_.buffer, buf_v_cache_.buffer};
        lg.ds_rope_kv = alloc_and_update_ds(pipe_rope_kv_.dsl, rk_bufs, 6);

        VkBuffer gqa_bufs[4] = {buf_q_.buffer, buf_k_cache_.buffer, buf_v_cache_.buffer,
                                buf_attn_out_.buffer};
        lg.ds_gqa = alloc_and_update_ds(pipe_gqa_.dsl, gqa_bufs, 4);

        VkBuffer o_dst = spec_.sandwich_norm ? buf_proj_out_.buffer : buf_hidden_.buffer;
        if (!(st = upload_linear_weight(*o_w, o_b, buf_attn_out_.buffer, o_dst, &lg.o_w)).ok()) {
            shutdown();
            return st;
        }

        if (spec_.sandwich_norm) {
            const TensorView* pan = req_tensor(weights, p + "post_attn_norm.weight", &st);
            if (!st.ok() || !(st = upload_fp32_tensor(*pan, &lg.post_attn_norm_w)).ok()) {
                shutdown();
                return st;
            }
            VkBuffer pn_b[3] = {buf_proj_out_.buffer, lg.post_attn_norm_w.buffer,
                                buf_proj_out_.buffer};
            lg.ds_post_attn_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, pn_b, 3);
            VkBuffer add_b[2] = {buf_hidden_.buffer, buf_proj_out_.buffer};
            lg.ds_add_post_attn = alloc_and_update_ds(pipe_elem_.dsl, add_b, 2);
        }

        if (!(st = upload_fp32_tensor(*ffn_norm, &lg.ffn_norm_w)).ok()) {
            shutdown();
            return st;
        }
        VkBuffer fn_bufs[3] = {buf_hidden_.buffer, lg.ffn_norm_w.buffer, buf_norm_.buffer};
        lg.ds_ffn_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, fn_bufs, 3);

        VkBuffer down_dst = spec_.sandwich_norm ? buf_proj_out_.buffer : buf_hidden_.buffer;
        if (gated_ffn) {
            if (!(st = upload_linear_weight(*ffn_gate, ffn_gate_b, buf_norm_.buffer,
                                            buf_ffn_gate_.buffer, &lg.ffn_gate_w))
                     .ok() ||
                !(st = upload_linear_weight(*ffn_up, ffn_up_b, buf_norm_.buffer, buf_ffn_up_.buffer,
                                            &lg.ffn_up_w))
                     .ok() ||
                !(st = upload_linear_weight(*ffn_down, ffn_down_b, buf_ffn_gate_.buffer, down_dst,
                                            &lg.ffn_down_w))
                     .ok()) {
                shutdown();
                return st;
            }
            VkBuffer act_b[2] = {buf_ffn_gate_.buffer, buf_ffn_up_.buffer};
            lg.ds_ffn_act = alloc_and_update_ds(pipe_elem_.dsl, act_b, 2);
        } else {
            if (!(st = upload_linear_weight(*ffn_up, ffn_up_b, buf_norm_.buffer, buf_ffn_up_.buffer,
                                            &lg.ffn_up_w))
                     .ok() ||
                !(st = upload_linear_weight(*ffn_down, ffn_down_b, buf_ffn_up_.buffer, down_dst,
                                            &lg.ffn_down_w))
                     .ok()) {
                shutdown();
                return st;
            }
            VkBuffer act_b[2] = {buf_ffn_up_.buffer, buf_dummy_.buffer};
            lg.ds_ffn_act = alloc_and_update_ds(pipe_elem_.dsl, act_b, 2);
        }

        if (spec_.sandwich_norm) {
            const TensorView* pfn = req_tensor(weights, p + "post_ffn_norm.weight", &st);
            if (!st.ok() || !(st = upload_fp32_tensor(*pfn, &lg.post_ffn_norm_w)).ok()) {
                shutdown();
                return st;
            }
            VkBuffer pn_b[3] = {buf_proj_out_.buffer, lg.post_ffn_norm_w.buffer,
                                buf_proj_out_.buffer};
            lg.ds_post_ffn_norm = alloc_and_update_ds(pipe_rmsnorm_.dsl, pn_b, 3);
            VkBuffer add_b[2] = {buf_hidden_.buffer, buf_proj_out_.buffer};
            lg.ds_add_post_ffn = alloc_and_update_ds(pipe_elem_.dsl, add_b, 2);
        }
    }

    // Final norm & lm_head
    if (!(st = upload_fp32_tensor(*final_norm_tv, &final_norm_w_)).ok()) {
        shutdown();
        return st;
    }
    VkBuffer fnorm_b[3] = {buf_hidden_.buffer, final_norm_w_.buffer, buf_norm_.buffer};
    ds_final_norm_ = alloc_and_update_ds(pipe_rmsnorm_.dsl, fnorm_b, 3);

    if (!(st = upload_linear_weight(*lm_head_tv, nullptr, buf_norm_.buffer, buf_logits_.buffer,
                                    &lm_head_w_))
             .ok()) {
        shutdown();
        return st;
    }

    if (spec_.final_logit_softcap > 0.0f) {
        VkBuffer sc_b[2] = {buf_logits_.buffer, buf_dummy_.buffer};
        ds_final_softcap_ = alloc_and_update_ds(pipe_elem_.dsl, sc_b, 2);
    }

    kv_cur_len_ = 0;

    LLM_LOG_INFO("Vulkan backend ready: gpu='%s' uma=%d weights=%.1f MiB kv_fp16=%.1f MiB "
                 "lm_head_slices=%zu max_ssbo=%.0f MiB",
                 device_name_.c_str(), is_uma_ ? 1 : 0,
                 static_cast<double>(weight_bytes_) / (1024.0 * 1024.0),
                 static_cast<double>(kv_bytes_) / (1024.0 * 1024.0), lm_head_w_.slices.size(),
                 static_cast<double>(max_ssbo_range_) / (1024.0 * 1024.0));
    return Status::Ok();
}

void VulkanBackend::cmd_barrier() {
    VkMemoryBarrier bar{};
    bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    api_.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &bar, 0, nullptr, 0,
                              nullptr);
}

void VulkanBackend::cmd_linear(const LinearWeightGpu& lw,
                               uint32_t seq_len,
                               uint32_t x_offset,
                               bool add_residual) {
    const PipelineEntry* pipe = &pipe_fp32_;
    uint32_t rows_per_wg = 4u;
    if (lw.gpu_dtype == DType::INT4_G32) {
        pipe = &pipe_q4_;
        rows_per_wg = 8u;
    } else if (lw.gpu_dtype == DType::INT8) {
        pipe = &pipe_q8_;
    } else if (lw.gpu_dtype == DType::FP16) {
        pipe = &pipe_fp16_;
    }

    api_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->pipeline);
    for (const auto& sl : lw.slices) {
        MatvecPC pc{};
        pc.in_dim = lw.in_dim;
        pc.out_dim = lw.out_dim;
        pc.row_offset = sl.row_offset;
        pc.slice_rows = sl.slice_rows;
        pc.x_offset = x_offset;
        pc.has_bias = lw.has_bias ? 1u : 0u;
        pc.add_residual = add_residual ? 1u : 0u;
        pc.reserved = 0u;

        api_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe->layout, 0, 1,
                                     &sl.desc_set, 0, nullptr);
        api_.vkCmdPushConstants(cmd_, pipe->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                                &pc);
        const uint32_t gx = (sl.slice_rows + rows_per_wg - 1u) / rows_per_wg;
        api_.vkCmdDispatch(cmd_, gx, seq_len, 1u);
    }
}

void VulkanBackend::cmd_rmsnorm(VkDescriptorSet ds,
                                uint32_t n_rows,
                                uint32_t dim,
                                uint32_t x_offset,
                                float eps,
                                float weight_offset) {
    RmsNormPC pc{dim, x_offset, eps, weight_offset};
    api_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rmsnorm_.pipeline);
    api_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rmsnorm_.layout, 0, 1,
                                 &ds, 0, nullptr);
    api_.vkCmdPushConstants(cmd_, pipe_rmsnorm_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                            &pc);
    api_.vkCmdDispatch(cmd_, n_rows, 1u, 1u);
}

void VulkanBackend::cmd_elementwise(VkDescriptorSet ds,
                                    uint32_t count,
                                    uint32_t mode,
                                    float param) {
    ElemPC pc{count, mode, param};
    api_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_.pipeline);
    api_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_elem_.layout, 0, 1, &ds,
                                 0, nullptr);
    api_.vkCmdPushConstants(cmd_, pipe_elem_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc),
                            &pc);
    api_.vkCmdDispatch(cmd_, (count + 255u) / 256u, 1u, 1u);
}

Status VulkanBackend::forward(const int32_t* token_ids,
                              int32_t seq_len,
                              int32_t pos_offset,
                              float* logits_out) {
    if (!token_ids || seq_len <= 0 || seq_len > max_chunk_ || !logits_out) {
        return Status::Error(LLM_ERR_INVALID_ARG, "vulkan: invalid forward arguments");
    }
    if (pos_offset < 0 || pos_offset + seq_len > max_ctx_) {
        return Status::Error(LLM_ERR_CONTEXT_FULL, "vulkan: sequence exceeds KV cache capacity");
    }
    for (int32_t t = 0; t < seq_len; ++t) {
        if (token_ids[t] < 0 || token_ids[t] >= spec_.vocab_size) {
            return Status::Error(LLM_ERR_INVALID_ARG, "vulkan: token_id out of vocab range");
        }
    }

    // 1. CPU embedding lookup directly into persistently mapped GPU hidden buffer (zero copy on UMA!)
    const int32_t h = spec_.hidden_size;
    const size_t hidden_bytes = static_cast<size_t>(seq_len) * static_cast<size_t>(h) * sizeof(float);
    float* hidden_dst = static_cast<float*>(buf_hidden_.mapped);
    ops::embedding_lookup_ref(*tok_emb_w_, token_ids, seq_len, h, spec_.embedding_scale,
                              hidden_dst);
    if (!buf_hidden_.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = buf_hidden_.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        api_.vkFlushMappedMemoryRanges(device_, 1, &range);
    }

    // 2. Record entire transformer forward pass in ONE command buffer
    api_.vkResetCommandBuffer(cmd_, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (api_.vkBeginCommandBuffer(cmd_, &bi) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkBeginCommandBuffer failed");
    }

    const uint32_t u_seq = static_cast<uint32_t>(seq_len);
    const uint32_t u_h = static_cast<uint32_t>(h);
    const uint32_t u_inter = static_cast<uint32_t>(spec_.intermediate_size);
    const uint32_t u_heads = static_cast<uint32_t>(spec_.n_heads);
    const uint32_t u_kv_heads = static_cast<uint32_t>(spec_.n_kv_heads);
    const uint32_t u_hd = static_cast<uint32_t>(spec_.head_dim);
    const uint32_t u_rot = static_cast<uint32_t>(spec_.rotary_dim());
    const uint32_t u_interleaved = (spec_.rope_layout == RopeLayout::Interleaved) ? 1u : 0u;
    const bool gated_ffn =
        (spec_.ffn_kind == FfnKind::SwiGLU || spec_.ffn_kind == FfnKind::GeGLU);

    for (int32_t layer = 0; layer < spec_.n_layers; ++layer) {
        const LayerGpu& lg = layers_[static_cast<size_t>(layer)];

        // Pre-attention RMSNorm
        cmd_rmsnorm(lg.ds_attn_norm, u_seq, u_h, 0u, spec_.norm_eps, spec_.norm_weight_offset);
        cmd_barrier();

        // Q, K, V projections concurrently (single barrier after all 3)
        cmd_linear(lg.q_w, u_seq, 0u, false);
        cmd_linear(lg.k_w, u_seq, 0u, false);
        cmd_linear(lg.v_w, u_seq, 0u, false);
        cmd_barrier();

        if (spec_.qk_norm) {
            cmd_rmsnorm(lg.ds_q_norm, u_seq * u_heads, u_hd, 0u, spec_.qk_norm_eps,
                        spec_.norm_weight_offset);
            cmd_rmsnorm(lg.ds_k_norm, u_seq * u_kv_heads, u_hd, 0u, spec_.qk_norm_eps,
                        spec_.norm_weight_offset);
            cmd_barrier();
        }

        // Fused RoPE + GPU FP16 KV Cache write
        {
            RopeKvPC rpc{};
            rpc.n_heads = u_heads;
            rpc.n_kv_heads = u_kv_heads;
            rpc.head_dim = u_hd;
            rpc.rotary_dim = u_rot;
            rpc.pos_offset = static_cast<uint32_t>(pos_offset);
            rpc.layer_kv_stride_u32 = layer_kv_stride_u32_;
            rpc.layer = static_cast<uint32_t>(layer);
            rpc.interleaved = u_interleaved;

            api_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rope_kv_.pipeline);
            api_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_rope_kv_.layout,
                                         0, 1, &lg.ds_rope_kv, 0, nullptr);
            api_.vkCmdPushConstants(cmd_, pipe_rope_kv_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(rpc), &rpc);
            api_.vkCmdDispatch(cmd_, std::max(u_heads, u_kv_heads), u_seq, 1u);
            cmd_barrier();
        }

        // Tiled GQA Causal Attention on GPU FP16 KV Cache
        {
            const int32_t win = spec_.layer_sliding_window(layer);
            GqaPC gpc{};
            gpc.n_heads = u_heads;
            gpc.n_kv_heads = u_kv_heads;
            gpc.head_dim = u_hd;
            gpc.pos_offset = static_cast<uint32_t>(pos_offset);
            gpc.layer_kv_stride_u32 = layer_kv_stride_u32_;
            gpc.layer = static_cast<uint32_t>(layer);
            gpc.sliding_window = (win > 0) ? static_cast<uint32_t>(win) : 0u;
            gpc.attn_scale = (spec_.attn_scale > 0.0f)
                                 ? spec_.attn_scale
                                 : (1.0f / std::sqrt(static_cast<float>(spec_.head_dim)));
            gpc.logit_softcap = spec_.attn_logit_softcap;

            api_.vkCmdBindPipeline(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa_.pipeline);
            api_.vkCmdBindDescriptorSets(cmd_, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_gqa_.layout, 0,
                                         1, &lg.ds_gqa, 0, nullptr);
            api_.vkCmdPushConstants(cmd_, pipe_gqa_.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                    sizeof(gpc), &gpc);
            api_.vkCmdDispatch(cmd_, u_heads, u_seq, 1u);
            cmd_barrier();
        }

        // Output projection (fused residual add when !sandwich_norm)
        cmd_linear(lg.o_w, u_seq, 0u, !spec_.sandwich_norm);
        cmd_barrier();

        if (spec_.sandwich_norm) {
            cmd_rmsnorm(lg.ds_post_attn_norm, u_seq, u_h, 0u, spec_.norm_eps,
                        spec_.norm_weight_offset);
            cmd_barrier();
            cmd_elementwise(lg.ds_add_post_attn, u_seq * u_h, 2u);
            cmd_barrier();
        }

        // Pre-FFN RMSNorm
        cmd_rmsnorm(lg.ds_ffn_norm, u_seq, u_h, 0u, spec_.norm_eps, spec_.norm_weight_offset);
        cmd_barrier();

        if (gated_ffn) {
            // Gate & Up projections concurrently
            cmd_linear(lg.ffn_gate_w, u_seq, 0u, false);
            cmd_linear(lg.ffn_up_w, u_seq, 0u, false);
            cmd_barrier();

            cmd_elementwise(lg.ds_ffn_act, u_seq * u_inter, gated_act_mode(spec_.ffn_activation));
            cmd_barrier();
        } else {
            cmd_linear(lg.ffn_up_w, u_seq, 0u, false);
            cmd_barrier();

            cmd_elementwise(lg.ds_ffn_act, u_seq * u_inter, unary_act_mode(spec_.ffn_activation));
            cmd_barrier();
        }

        // Down projection (fused residual add when !sandwich_norm)
        cmd_linear(lg.ffn_down_w, u_seq, 0u, !spec_.sandwich_norm);
        cmd_barrier();

        if (spec_.sandwich_norm) {
            cmd_rmsnorm(lg.ds_post_ffn_norm, u_seq, u_h, 0u, spec_.norm_eps,
                        spec_.norm_weight_offset);
            cmd_barrier();
            cmd_elementwise(lg.ds_add_post_ffn, u_seq * u_h, 2u);
            cmd_barrier();
        }
    }

    // 3. Final RMSNorm + lm_head ONLY for last token position
    const uint32_t last_x_off = static_cast<uint32_t>(seq_len - 1) * u_h;
    cmd_rmsnorm(ds_final_norm_, 1u, u_h, last_x_off, spec_.norm_eps, spec_.norm_weight_offset);
    cmd_barrier();

    cmd_linear(lm_head_w_, 1u, 0u, false);

    if (spec_.final_logit_softcap > 0.0f) {
        cmd_barrier();
        cmd_elementwise(ds_final_softcap_, static_cast<uint32_t>(spec_.vocab_size), 3u,
                        spec_.final_logit_softcap);
    }

    // Ensure GPU shader writes to host-visible logits buffer are visible to host CPU
    VkMemoryBarrier host_bar{};
    host_bar.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host_bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    host_bar.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    api_.vkCmdPipelineBarrier(cmd_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_bar, 0, nullptr, 0, nullptr);

    if (api_.vkEndCommandBuffer(cmd_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkEndCommandBuffer failed");
    }

    // 4. Single submit + single fence wait
    api_.vkResetFences(device_, 1, &fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    if (api_.vkQueueSubmit(queue_, 1, &si, fence_) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkQueueSubmit failed");
    }
    if (api_.vkWaitForFences(device_, 1, &fence_, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
        return Status::Error(LLM_ERR_INTERNAL, "vulkan: vkWaitForFences failed");
    }

    // 5. Read logits from persistently mapped buffer
    if (!buf_logits_.coherent) {
        VkMappedMemoryRange range{};
        range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        range.memory = buf_logits_.memory;
        range.offset = 0;
        range.size = VK_WHOLE_SIZE;
        api_.vkInvalidateMappedMemoryRanges(device_, 1, &range);
    }
    std::memcpy(logits_out, buf_logits_.mapped,
                static_cast<size_t>(spec_.vocab_size) * sizeof(float));

    (void)hidden_bytes;
    kv_cur_len_ = pos_offset + seq_len;
    return Status::Ok();
}

}  // namespace vk
}  // namespace llm

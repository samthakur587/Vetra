#include "backends/vulkan/vk_loader.h"

#include <dlfcn.h>

namespace llm {
namespace vk {

bool VkApi::load_library() {
    if (lib_handle) return true;

#if defined(__ANDROID__)
    static const char* kCandidates[] = {"libvulkan.so"};
#elif defined(__APPLE__)
    static const char* kCandidates[] = {"libvulkan.1.dylib", "libMoltenVK.dylib"};
#else
    static const char* kCandidates[] = {"libvulkan.so.1", "libvulkan.so"};
#endif

    for (const char* name : kCandidates) {
        lib_handle = ::dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (lib_handle) break;
    }
    if (!lib_handle) return false;

    vkGetInstanceProcAddr =
        reinterpret_cast<PFN_vkGetInstanceProcAddr>(::dlsym(lib_handle, "vkGetInstanceProcAddr"));
    if (!vkGetInstanceProcAddr) {
        unload();
        return false;
    }

    vkCreateInstance = reinterpret_cast<PFN_vkCreateInstance>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance"));
    vkEnumerateInstanceVersion = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
        vkGetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion"));
    if (!vkCreateInstance) {
        unload();
        return false;
    }
    return true;
}

bool VkApi::load_instance_procs(VkInstance instance) {
#define LOAD_INST(fn)                                                           \
    do {                                                                        \
        fn = reinterpret_cast<PFN_##fn>(vkGetInstanceProcAddr(instance, #fn));  \
        if (!fn) return false;                                                  \
    } while (0)

    LOAD_INST(vkDestroyInstance);
    LOAD_INST(vkEnumeratePhysicalDevices);
    LOAD_INST(vkGetPhysicalDeviceProperties);
    LOAD_INST(vkGetPhysicalDeviceMemoryProperties);
    LOAD_INST(vkGetPhysicalDeviceQueueFamilyProperties);
    LOAD_INST(vkCreateDevice);
    LOAD_INST(vkGetDeviceProcAddr);

#undef LOAD_INST
    return true;
}

bool VkApi::load_device_procs(VkDevice device) {
#define LOAD_DEV(fn)                                                        \
    do {                                                                    \
        fn = reinterpret_cast<PFN_##fn>(vkGetDeviceProcAddr(device, #fn));  \
        if (!fn) return false;                                              \
    } while (0)

    LOAD_DEV(vkDestroyDevice);
    LOAD_DEV(vkGetDeviceQueue);
    LOAD_DEV(vkDeviceWaitIdle);

    LOAD_DEV(vkCreateBuffer);
    LOAD_DEV(vkDestroyBuffer);
    LOAD_DEV(vkGetBufferMemoryRequirements);
    LOAD_DEV(vkAllocateMemory);
    LOAD_DEV(vkFreeMemory);
    LOAD_DEV(vkBindBufferMemory);
    LOAD_DEV(vkMapMemory);
    LOAD_DEV(vkUnmapMemory);
    LOAD_DEV(vkFlushMappedMemoryRanges);
    LOAD_DEV(vkInvalidateMappedMemoryRanges);

    LOAD_DEV(vkCreateShaderModule);
    LOAD_DEV(vkDestroyShaderModule);
    LOAD_DEV(vkCreateDescriptorSetLayout);
    LOAD_DEV(vkDestroyDescriptorSetLayout);
    LOAD_DEV(vkCreatePipelineLayout);
    LOAD_DEV(vkDestroyPipelineLayout);
    LOAD_DEV(vkCreateComputePipelines);
    LOAD_DEV(vkDestroyPipeline);

    LOAD_DEV(vkCreateDescriptorPool);
    LOAD_DEV(vkDestroyDescriptorPool);
    LOAD_DEV(vkAllocateDescriptorSets);
    LOAD_DEV(vkUpdateDescriptorSets);

    LOAD_DEV(vkCreateCommandPool);
    LOAD_DEV(vkDestroyCommandPool);
    LOAD_DEV(vkAllocateCommandBuffers);
    LOAD_DEV(vkResetCommandBuffer);
    LOAD_DEV(vkBeginCommandBuffer);
    LOAD_DEV(vkEndCommandBuffer);

    LOAD_DEV(vkCmdBindPipeline);
    LOAD_DEV(vkCmdBindDescriptorSets);
    LOAD_DEV(vkCmdPushConstants);
    LOAD_DEV(vkCmdDispatch);
    LOAD_DEV(vkCmdPipelineBarrier);
    LOAD_DEV(vkCmdCopyBuffer);

    LOAD_DEV(vkCreateFence);
    LOAD_DEV(vkDestroyFence);
    LOAD_DEV(vkResetFences);
    LOAD_DEV(vkWaitForFences);
    LOAD_DEV(vkQueueSubmit);

#undef LOAD_DEV
    return true;
}

void VkApi::unload() {
    if (lib_handle) {
        ::dlclose(lib_handle);
        lib_handle = nullptr;
    }
}

}  // namespace vk
}  // namespace llm

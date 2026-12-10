// MLIR GPU runtime wrappers (the mgpu* functions the GPU-to-LLVM lowering calls) on
// torch's XPU queue: kernels are appended to the Level Zero immediate command list
// behind torch's current SYCL queue, in torch's context and device, so they run in
// order with torch's own work and need no host synchronization. Same launch and
// argument handling as upstream's LevelZeroRuntimeWrappers.cpp; streams are that
// one queue (create/destroy/synchronize are no-ops), events are host waits on it.
//
// hmdSetQueue(queue) must name torch's queue before the JIT engine loads its
// modules (they are created in the queue's context).

#include <cstdio>
#include <cstdlib>
#include <variant>

#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <sycl/sycl.hpp>

namespace {

#define L0_SAFE_CALL(call)                                                     \
  do {                                                                         \
    ze_result_t status = (call);                                               \
    if (status != ZE_RESULT_SUCCESS) {                                         \
      std::fprintf(stderr, "hmd torch-queue runtime: %s: L0 error %#x\n",      \
                   #call, static_cast<unsigned>(status));                      \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

struct Queue {
  sycl::queue *queue = nullptr;
  ze_context_handle_t context = nullptr;
  ze_device_handle_t device = nullptr;
  ze_command_list_handle_t list = nullptr;
  // torch's device index and stream id of ``queue`` (hmdSetQueueKey), -1 unknown.
  int64_t torchDevice = -1, torchStream = -1;
};

Queue &slot() {
  static Queue q;
  return q;
}

Queue &current() {
  Queue &q = slot();
  if (!q.list) {
    std::fprintf(stderr, "hmd torch-queue runtime: no queue set (hmdSetQueue)\n");
    std::abort();
  }
  return q;
}

void sync() { L0_SAFE_CALL(zeCommandListHostSynchronize(current().list, UINT64_MAX)); }

ze_module_handle_t loadModule(const void *data, size_t size, ze_module_format_t format) {
  Queue &q = current();
  ze_module_desc_t desc = {ZE_STRUCTURE_TYPE_MODULE_DESC, nullptr, format, size,
                           static_cast<const uint8_t *>(data), nullptr, nullptr};
  ze_module_handle_t module;
  ze_module_build_log_handle_t log;
  ze_result_t result = zeModuleCreate(q.context, q.device, &desc, &module, &log);
  if (result != ZE_RESULT_SUCCESS) {
    size_t n = 0;
    zeModuleBuildLogGetString(log, &n, nullptr);
    std::string text(n, ' ');
    zeModuleBuildLogGetString(log, &n, text.data());
    std::fprintf(stderr, "hmd torch-queue runtime: module build failed (%#x):\n%s\n",
                 static_cast<unsigned>(result), text.c_str());
    std::abort();
  }
  zeModuleBuildLogDestroy(log);
  return module;
}

} // namespace

// Returns 0 on success, 1 if the queue has no immediate command list.
extern "C" int hmdSetQueue(void *queuePtr) {
  Queue &q = slot();
  auto *queue = static_cast<sycl::queue *>(queuePtr);
  if (q.queue == queue)
    return 0;
  auto native = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*queue);
  if (!std::holds_alternative<ze_command_list_handle_t>(native))
    return 1;
  q.queue = queue;
  q.list = std::get<ze_command_list_handle_t>(native);
  q.context = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue->get_context());
  q.device = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue->get_device());
  q.torchDevice = q.torchStream = -1;
  return 0;
}

// hmdSetQueue, naming the queue as torch's stream ``stream`` of device ``device``.
extern "C" int hmdSetQueueKey(void *queuePtr, int64_t device, int64_t stream) {
  const int status = hmdSetQueue(queuePtr);
  if (status == 0) {
    slot().torchDevice = device;
    slot().torchStream = stream;
  }
  return status;
}

// Whether kernels launch on torch's stream ``stream`` of device ``device`` (the
// native call path asks before each call).
extern "C" int hmdIsQueue(int64_t device, int64_t stream) {
  const Queue &q = slot();
  return q.list && q.torchDevice == device && q.torchStream == stream;
}

extern "C" void hmdSynchronize() { sync(); }

// The streams of the generated host code are torch's queue.
extern "C" void *mgpuStreamCreate() { return current().list; }
extern "C" void mgpuStreamSynchronize(void *) {}
extern "C" void mgpuStreamDestroy(void *) {}
extern "C" void mgpuStreamWaitEvent(void *, void *) {}
extern "C" void *mgpuEventCreate() { return current().list; }
extern "C" void mgpuEventDestroy(void *) {}
extern "C" void mgpuEventSynchronize(void *) { sync(); }
extern "C" void mgpuEventRecord(void *, void *) {}

extern "C" void *mgpuMemAlloc(uint64_t size, void *, bool isShared) {
  Queue &q = current();
  void *ptr = nullptr;
  if (isShared) {
    ze_device_mem_alloc_desc_t ddesc = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_host_mem_alloc_desc_t hdesc = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    L0_SAFE_CALL(zeMemAllocShared(q.context, &ddesc, &hdesc, size, 64, q.device, &ptr));
  } else {
    ze_device_mem_alloc_desc_t ddesc = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    L0_SAFE_CALL(zeMemAllocDevice(q.context, &ddesc, size, 64, q.device, &ptr));
  }
  return ptr;
}

// Kernels using the buffer may still be in flight: wait for them first.
extern "C" void mgpuMemFree(void *ptr, void *) {
  if (!ptr)
    return;
  sync();
  L0_SAFE_CALL(zeMemFree(current().context, ptr));
}

extern "C" void mgpuMemcpy(void *dst, void *src, size_t bytes, void *) {
  L0_SAFE_CALL(zeCommandListAppendMemoryCopy(current().list, dst, src, bytes, nullptr, 0, nullptr));
}

template <typename T>
static void memsetPattern(void *dst, T value, size_t count) {
  L0_SAFE_CALL(zeCommandListAppendMemoryFill(current().list, dst, &value, sizeof(T),
                                             count * sizeof(T), nullptr, 0, nullptr));
}
extern "C" void mgpuMemset32(void *dst, unsigned int value, size_t count, void *) {
  memsetPattern(dst, value, count);
}
extern "C" void mgpuMemset16(void *dst, unsigned short value, size_t count, void *) {
  memsetPattern(dst, value, count);
}

extern "C" ze_module_handle_t mgpuModuleLoad(const void *data, size_t size) {
  return loadModule(data, size, ZE_MODULE_FORMAT_NATIVE);
}

// SPIR-V embedded with a null terminator (upstream's embedBinaryImpl).
extern "C" ze_module_handle_t mgpuModuleLoadJIT(void *data, int, size_t size) {
  return loadModule(data, size - 1, ZE_MODULE_FORMAT_IL_SPIRV);
}

extern "C" ze_kernel_handle_t mgpuModuleGetFunction(ze_module_handle_t module, const char *name) {
  ze_kernel_desc_t desc = {};
  desc.pKernelName = name;
  ze_kernel_handle_t kernel;
  L0_SAFE_CALL(zeKernelCreate(module, &desc, &kernel));
  return kernel;
}

extern "C" void mgpuLaunchKernel(ze_kernel_handle_t kernel, size_t gridX, size_t gridY,
                                 size_t gridZ, size_t blockX, size_t blockY, size_t blockZ,
                                 int32_t sharedMemBytes, void *, void **params, void **,
                                 size_t paramsCount) {
  if (sharedMemBytes > 0) {
    paramsCount = paramsCount - 1;
    L0_SAFE_CALL(zeKernelSetArgumentValue(kernel, paramsCount, sharedMemBytes, nullptr));
  }
  for (size_t i = 0; i < paramsCount; ++i)
    L0_SAFE_CALL(zeKernelSetArgumentValue(kernel, static_cast<uint32_t>(i), sizeof(void *),
                                          params[i]));
  L0_SAFE_CALL(zeKernelSetGroupSize(kernel, blockX, blockY, blockZ));
  ze_group_count_t dispatch = {static_cast<uint32_t>(gridX), static_cast<uint32_t>(gridY),
                               static_cast<uint32_t>(gridZ)};
  L0_SAFE_CALL(zeCommandListAppendLaunchKernel(current().list, kernel, &dispatch, nullptr, 0,
                                               nullptr));
}

extern "C" void mgpuModuleUnload(ze_module_handle_t module) {
  sync();
  L0_SAFE_CALL(zeModuleDestroy(module));
}

extern "C" void mgpuSetDefaultDevice(int32_t) {}

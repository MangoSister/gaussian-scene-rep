#pragma once
// Task and asset registration. main() combines the core tasks (core_tasks.cpp) with the extra tasks in
// extra_tasks.cpp, which the public release replaces with an empty stub.
#include "ks/config.h"
#include <initializer_list>
#include <span>
#include <string_view>

#define DECLARE_TASK(ENTRY_POINT) void ENTRY_POINT(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)

// What a task needs from the GPU. main() initializes Vulkan/Slang (and CUDA on the same device) only if some task in
// the config needs it, so CPU-only configs run on machines without a usable Vulkan device.
enum class TaskGpuNeeds
{
    None,         // CPU only. CUDA/OptiX may still be initialized lazily via gsr::require_cuda().
    Vulkan,       // Vulkan/Slang + CUDA, no window.
    VulkanWindow, // Vulkan/Slang + CUDA + swapchain/window support.
};

using TaskFn = void (*)(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id);

struct TaskEntry
{
    const char *name;
    TaskFn run;
    TaskGpuNeeds gpu_needs;
};

// Asset types load in registration order (later types can refer to earlier ones), so main() registers the core types
// first.
void register_core_assets(ks::ConfigService &cfg);
std::span<const TaskEntry> core_tasks();

void register_extra_assets(ks::ConfigService &cfg);
std::span<const TaskEntry> extra_tasks();

// If the task's config lacks any of `keys`, logs all the missing ones and exits.
void require_task_keys(const ks::ConfigArgs &args, std::string_view task, std::initializer_list<std::string_view> keys);

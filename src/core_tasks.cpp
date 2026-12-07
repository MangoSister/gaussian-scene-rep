#include "tasks.h"
#include "gaussian.h"
#include "gaussian_compress.h"
#include "ks/basic_assets.h"
#include "ks/light.h"
#include "ks/log_util.h"
#include "ks/tonemap.h"
#include <cstdlib>
#include <string>

DECLARE_TASK(render_cpu);
DECLARE_TASK(export_scene_asset);
DECLARE_TASK(render_gpu);
DECLARE_TASK(render_gpu_interactive);

void register_core_assets(ks::ConfigService &cfg)
{
    ks::register_basic_assets(cfg);
    cfg.register_asset("gaussian_scene", create_gaussian_scene_asset);
}

std::span<const TaskEntry> core_tasks()
{
    static const TaskEntry tasks[] = {
        // denoise = true initializes CUDA lazily (OfflineDenoiser).
        {"render_cpu", render_cpu, TaskGpuNeeds::None},
        {"render_gpu", render_gpu, TaskGpuNeeds::Vulkan},
        {"render_gpu_interactive", render_gpu_interactive, TaskGpuNeeds::VulkanWindow},
        {"export_scene_asset", export_scene_asset, TaskGpuNeeds::None},
        {"compress_scene", compress_scene, TaskGpuNeeds::None},
        {"convert_hdri_to_equal_area", ks::convert_hdri_to_equal_area, TaskGpuNeeds::None},
        {"tonemap", ks::tonemap, TaskGpuNeeds::None},
    };
    return tasks;
}

void require_task_keys(const ks::ConfigArgs &args, std::string_view task, std::initializer_list<std::string_view> keys)
{
    std::string missing;
    for (std::string_view key : keys) {
        if (!args.contains(key)) {
            missing += missing.empty() ? "" : ", ";
            missing += key;
        }
    }
    if (!missing.empty()) {
        ks::get_default_logger().critical("[{}] Missing required setting(s): {}", task, missing);
        std::exit(EXIT_FAILURE);
    }
}

#include "gpu_runtime.h"
#include "tasks.h"
#include "ks/assertion.h"
#include "ks/config.h"
#include "ks/cuda/api_error.h"
#include "ks/gpu/ksvk.h"
#include "ks/log_util.h"
#include "ks/parallel.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string_view>
namespace fs = std::filesystem;
#include <cxxopts.hpp>

#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// Don't reorder these headers...
// clang-format off
#include <windows.h>
#include <volk.h>
#include <vulkan/vulkan_win32.h>
// clang-format on
#elif defined(__linux__)

#endif

using namespace ks;

namespace
{

// Set once main() has created the default logger, so the assert handler can flush it before exiting.
spdlog::logger *assert_logger = nullptr;

// PPK's default handler asks "Press (I)gnore / ... A(b)ort" on stdin for ASSERT failures, and spins forever when
// stdin is at EOF (scripted runs), so a failed ASSERT looked like a hang. Print the failure and exit instead, or
// break into the debugger when one is attached. Set GSR_ASSERT_PROMPT=1 to get the interactive prompt back.
ppk::assert::implementation::AssertAction::AssertAction gsr_assert_handler(const char *file, int line,
                                                                           const char *function,
                                                                           const char *expression, int level,
                                                                           const char *message)
{
    namespace impl = ppk::assert::implementation;
    const char *level_name = level >= impl::AssertLevel::Fatal   ? "fatal"
                             : level >= impl::AssertLevel::Error ? "error"
                             : level >= impl::AssertLevel::Debug ? "debug"
                                                                 : "warning";
    fprintf(stderr, "Assertion (%s) failed: %s\n  in %s:%d, function %s\n", level_name, expression, file, line,
            function);
    if (message && message[0]) {
        fprintf(stderr, "  message: %s\n", message);
    }
    fflush(stderr);
    if (assert_logger) {
        assert_logger->error("Assertion ({}) failed: {} in {}:{} {}", level_name, expression, file, line,
                             message ? message : "");
        assert_logger->flush();
    }

    if (level < impl::AssertLevel::Debug) {
        return impl::AssertAction::None; // Warnings never stop the program.
    }
    if (level < impl::AssertLevel::Fatal && level >= impl::AssertLevel::Error) {
        return impl::AssertAction::Throw; // Same as the default handler.
    }
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
    if (IsDebuggerPresent()) {
        return impl::AssertAction::Break;
    }
#endif
    // Exit directly rather than abort(): abort() can pop up a Windows Error Reporting dialog, which would block
    // unattended runs just like the stdin prompt did.
    fflush(stdout);
    std::_Exit(EXIT_FAILURE);
}

const TaskEntry *find_task(std::string_view task_type)
{
    for (std::span<const TaskEntry> tasks : {core_tasks(), extra_tasks()}) {
        for (const TaskEntry &task : tasks) {
            if (task_type == task.name) {
                return &task;
            }
        }
    }
    return nullptr;
}

} // namespace

int main(int argc, char *argv[])
{
    if (const char *prompt = std::getenv("GSR_ASSERT_PROMPT"); !(prompt && std::string_view(prompt) == "1")) {
        ppk::assert::implementation::setAssertHandler(gsr_assert_handler);
    }

    cxxopts::Options options("gsr", "Gaussian Scene Representation");
    // clang-format off
    options.add_options()
        ("n,nthreads", "number of cpu threads", cxxopts::value<int>()->default_value("0"))
        ("d,device", "gpu device index", cxxopts::value<int>()->default_value("0"))
        ("v,validation", "vulkan validation layer (debugging)", cxxopts::value<int>()->default_value("0"))
        ("w,window", "deprecated and ignored: window/swapchain support is enabled automatically for tasks that need it", cxxopts::value<int>()->default_value("0"))
        ("h,help", "print usage")
        ("c,config", "config file (required)", cxxopts::value<std::string>())
        ("r,asset_root_dir", "asset root dir", cxxopts::value<std::string>()->default_value(DATA_DIR));
    // clang-format on
    cxxopts::ParseResult args;
    try {
        args = options.parse(argc, argv);
    } catch (const cxxopts::exceptions::exception &e) {
        fprintf(stderr, "Error parsing command line: %s\n\n%s\n", e.what(), options.help().c_str());
        return EXIT_FAILURE;
    }
    if (args.count("help")) {
        printf("%s\n", options.help().c_str());
        return EXIT_SUCCESS;
    }
    if (!args.count("config")) {
        fprintf(stderr, "No config file given (-c).\n\n%s\n", options.help().c_str());
        return EXIT_FAILURE;
    }

    fs::path cfg_path(args["config"].as<std::string>());
    ConfigService cfg;
    std::string asset_root_dir = args["asset_root_dir"].as<std::string>();
    if (!asset_root_dir.empty()) {
        cfg.set_asset_root_dir(fs::path(asset_root_dir));
    }
    cfg.parse_file(cfg_path);

    assert_logger = &create_default_logger(cfg.output_directory() / "log.txt");

    // Check the task types up front, and initialize Vulkan/Slang (+ CUDA on the same device) only if some task needs
    // it.
    bool need_vulkan = false;
    bool need_window = false;
    for (const std::string &task_type : cfg.task_types()) {
        const TaskEntry *task = find_task(task_type);
        if (!task) {
            get_default_logger().critical("Unknown task type \"{}\" in {}", task_type, cfg_path.string());
            return EXIT_FAILURE;
        }
        need_vulkan |= (task->gpu_needs != TaskGpuNeeds::None);
        need_window |= (task->gpu_needs == TaskGpuNeeds::VulkanWindow);
    }

    int nthreads = args["nthreads"].as<int>();
    init_parallel(nthreads);

    int gpu_device = args["device"].as<int>();
    gsr::set_cuda_device_index(gpu_device);
    if (need_vulkan) {
        std::array<const char *, 1> shader_search_paths = {SHADER_DIR};
        bool vk_validation = (args["validation"].as<int>() != 0);

        vk::ContextArgs vkctx_args = get_default_context_args(vk_validation, need_window);
#if defined(WIN32) || defined(_WIN32) || defined(WIN64) || defined(_WIN64)
        vkctx_args.device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME);
        vkctx_args.device_extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME);
#elif defined(__linux__)
        vkctx_args.device_extensions.push_back(VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME);
        vkctx_args.device_extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
#endif

        const char *slang_profile = "spirv_1_6 + spvGroupNonUniformBallot + spvGroupNonUniformArithmetic";
        init_gpu(shader_search_paths, slang_profile, gpu_device, vkctx_args);

        // Same physical device as Vulkan (matched by UUID), as required by Vulkan-CUDA interop.
        gsr::init_cuda_on_vulkan_device(get_gpu_context());
    }

    // Asset types load in registration order.
    register_core_assets(cfg);
    register_extra_assets(cfg);
    cfg.load_assets();

    for (std::span<const TaskEntry> tasks : {core_tasks(), extra_tasks()}) {
        for (const TaskEntry &task : tasks) {
            cfg.register_task(task.name, task.run);
        }
    }
    cfg.run_all_tasks();

    return 0;
}
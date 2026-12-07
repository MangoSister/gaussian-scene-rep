#include "gaussian.h"
#include "gaussian_gpu.h"
#include "tasks.h"
#include "imgui/imgui.h"
#include "ks/config.h"
#include "ks/gpu/ksvk.h"
#include "ks/gpu/light.h"
#include "ks/log_util.h"
#include "ks/parallel.h"

#include "ks/gpu/vk_cuda_interop.h"
#include "optix_denoiser.h"

using namespace ks;

static void optix_context_log_cb(uint32_t level, const char *tag, const char *message, void * /*cbdata*/)
{
    if (level < 4) {
        fprintf(stderr, "OptiX log [%u] [%s]:[%s]\n", level, tag, message);
    }
}

namespace post_params_bindings
{
constexpr uint32_t input = 0;
constexpr uint32_t output = 1;
} // namespace post_params_bindings

// A Vulkan buffer that CUDA (OptiX) reads or writes. The denoiser works on buffers rather than images: OptiX needs a
// known, tightly packed layout (row stride = width * pixel size).
struct CudaSharedBuffer
{
    vk::AutoRelease<vk::Buffer> buffer;
    cudaExternalMemory_t cuda_mem = nullptr;
    CUdeviceptr cuda_ptr = 0;
};

static CudaSharedBuffer create_cuda_shared_buffer(const std::shared_ptr<vk::Allocator> &allocator, VkDeviceSize size)
{
    CudaSharedBuffer b;
    // Dedicated memory, so CUDA can map the whole memory object from offset 0.
    b.buffer = vk::AutoRelease<vk::Buffer>(
        allocator,
        VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                           .size = size,
                           .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT},
        VMA_MEMORY_USAGE_AUTO, VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT, true);
    // CUDA keeps its own reference to the memory; the exported handle is closed when it goes out of scope.
    vk::ExportedMemoryHandle handle = allocator->export_memory(b.buffer->allocation);
    import_memory_vk_to_cuda((void **)&b.cuda_ptr, b.cuda_mem, handle);
    return b;
}

// Releases the CUDA mapping, then the Vulkan buffer. CUDA must be done with the buffer.
static void release_cuda_shared_buffer(CudaSharedBuffer &b)
{
    if (b.cuda_ptr) {
        cuda_check(cudaFree((void *)b.cuda_ptr));
    }
    if (b.cuda_mem) {
        cuda_check(cudaDestroyExternalMemory(b.cuda_mem));
    }
    b = CudaSharedBuffer{};
}

struct GPUGaussianInteractiveRendererArgs
{
    GfxAppArgs base;
    uint32_t render_width;
    uint32_t render_height;
    OptixDeviceContext optix_context;
};

static constexpr const char *tonemapper_names[] = {"Clamp", "ACES", "KhronosPbrNeutral"};

struct GPUGaussianInteractiveRenderer : public GfxApp
{
    GPUGaussianInteractiveRenderer(const GPUGaussianInteractiveRendererArgs &args);
    ~GPUGaussianInteractiveRenderer();

    void early_update();
    void update_imgui();
    void update();
    void encode_cmds();

    void key_callback(int key, int scancode, int action, int mods) override;
    void scroll_callback(double xoffset, double yoffset) override;
    void cursor_position_callback(double xpos, double ypos) override;
    void mouse_button_callback(int button, int action, int mods) override;

    void load_scene(const ks::ConfigArgs &args);
    // Returns whether new samples were rendered.
    bool render_main(VkCommandBuffer cb);
    VkCommandBuffer render_denoise(VkCommandBuffer cb);
    void render_post(VkCommandBuffer cb);

  protected:
    void resize(uint32_t width, uint32_t height) override;

  public:
    std::unique_ptr<GPUGaussianScene> scene;

    uint32_t render_width;
    uint32_t render_height;
    uint32_t crop_render_start_x;
    uint32_t crop_render_start_y;
    uint32_t crop_render_width;
    uint32_t crop_render_height;
    vec3 backdrop;
    bool include_background;
    uint32_t bounces;
    float clamp_indirect;
    float bounce_offset;
    uint32_t rng_seed;
    bool ignore_light_occlusion;

    uint32_t spp_per_frame = 1;
    bool want_temporal_accumulation = false;
    bool interrupt_temporal_accumulation = false;
    bool enable_temporal_accumulation = true;
    uint32_t spp_accumulate_target = 1024;
    uint32_t spp_accumulate_curr = 0;
    bool denoise = true;
    TonemapMode tonemap_mode = TonemapMode::KhronosPbrNeutral;

    std::optional<vec2> mouse_pos;
    std::optional<vec2> last_mouse_pos;
    BlenderStyleCameraController camera_ctrl;
    Camera camera;

    // light_system keeps raw pointers into light_setup, so light_setup is declared first (destroyed last).
    GPULightSetup light_setup;
    std::unique_ptr<GPULightSystem> light_system;

    // render_target and denoise_aux_albedo are in GENERAL at the end of every frame.
    vk::AutoRelease<vk::ImageWithView> render_target;
    vk::AutoRelease<vk::ImageWithView> denoise_aux_albedo;

    // Denoiser input (color, albedo) and output, shared with CUDA.
    CudaSharedBuffer denoise_color;
    CudaSharedBuffer denoise_albedo;
    CudaSharedBuffer denoise_output;
    // The denoised image that the post pass reads (GENERAL once written).
    vk::AutoRelease<vk::ImageWithView> render_target_denoised;
    // render_target_denoised holds the denoised current accumulation; no need to denoise again.
    bool denoised_valid = false;

    std::unique_ptr<LinkedSlangProgram> forward_renderer_megakernel_prog;
    std::unique_ptr<LinkedSlangProgram> post_kernel_prog;

    vk::ParameterBlockMeta forward_renderer_params_block_meta;
    std::vector<vk::ParameterBlock> forward_renderer_params_block;
    vk::ComputePipelineWithLayout forward_renderer_pipeline;
    std::vector<vk::AutoRelease<vk::FrequentUploadBuffer>> forward_renderer_uniforms;
    std::vector<vk::AutoRelease<vk::FrequentUploadBuffer>> gaussian_scene_constants;

    vk::ParameterBlockMeta post_param_block_meta;
    std::vector<vk::ParameterBlock> post_param_block;
    vk::ComputePipelineWithLayout post_pipeline;

    OptixDeviceContext optix_context;
    std::unique_ptr<OptiXDenoiser> denoiser;

    ExportedSemaphore vk_side_sem;
    cudaExternalSemaphore_t cuda_side_sem;
    uint64_t sem_timeline_value;
};

GPUGaussianInteractiveRenderer::GPUGaussianInteractiveRenderer(const GPUGaussianInteractiveRendererArgs &args)
    : GfxApp(args.base)
{
    SlangProgramBuilder prog_builder(*gpu->slang_session, gpu->vk.device, {"gsr.slang"});
    forward_renderer_megakernel_prog = prog_builder.build_program({"forward_renderer_megakernel"});
    post_kernel_prog = prog_builder.build_program({"post_kernel"});

    {
        vk::DescriptorSetHelper helper;
        helper.add_binding("render_target", {.binding = (uint32_t)forward_renderer_params_bindings::render_target,
                                             .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                             .descriptorCount = 1,
                                             .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        helper.add_binding("denoise_aux_albedo",
                           {.binding = (uint32_t)forward_renderer_params_bindings::denoise_aux_albedo,
                            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                            .descriptorCount = 1,
                            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        forward_renderer_params_block_meta =
            vk::ParameterBlockMeta(gpu->vk.device, max_frames_in_flight, std::move(helper));
        forward_renderer_params_block.resize(max_frames_in_flight);
        forward_renderer_params_block_meta.allocate_blocks(max_frames_in_flight, forward_renderer_params_block);
    }

    {
        forward_renderer_uniforms.resize(max_frames_in_flight);
        for (uint32_t i = 0; i < max_frames_in_flight; ++i) {
            forward_renderer_uniforms[i] = vk::AutoRelease<vk::FrequentUploadBuffer>(
                gpu->vk.allocator, VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                                      .size = sizeof(ForwardRendererParamsUniforms),
                                                      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT});
        }
    }
    {
        gaussian_scene_constants.resize(max_frames_in_flight);
        for (uint32_t i = 0; i < max_frames_in_flight; ++i) {
            gaussian_scene_constants[i] = vk::AutoRelease<vk::FrequentUploadBuffer>(
                gpu->vk.allocator, VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                                      .size = sizeof(GPUGaussianSceneConstants),
                                                      .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                                               VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT});
        }
    }

    {
        vk::DescriptorSetHelper helper;
        helper.add_binding("input", {.binding = post_params_bindings::input,
                                     .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                     .descriptorCount = 1,
                                     .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        helper.add_binding("output", {.binding = post_params_bindings::output,
                                      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                      .descriptorCount = 1,
                                      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT});
        post_param_block_meta = vk::ParameterBlockMeta(gpu->vk.device, max_frames_in_flight, std::move(helper));
        post_param_block.resize(max_frames_in_flight);
        post_param_block_meta.allocate_blocks(max_frames_in_flight, post_param_block);
    }
    {
        VkPipelineLayoutCreateInfo pipeline_layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        std::array<VkDescriptorSetLayout, 1> desc_layouts = {post_param_block_meta.desc_set_layout};
        pipeline_layout_ci.setLayoutCount = static_cast<uint32_t>(desc_layouts.size());
        pipeline_layout_ci.pSetLayouts = desc_layouts.data();
        pipeline_layout_ci.pushConstantRangeCount = 1;

        VkPushConstantRange pc_range{};
        pc_range.stageFlags = post_kernel_prog->entry_point_stages[0];
        pc_range.offset = 0;
        pc_range.size = sizeof(PostKernelPushConstants);
        pipeline_layout_ci.pPushConstantRanges = &pc_range;
        VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_ci.stage = post_kernel_prog->get_shader_stage_create_info(0);

        post_pipeline = vk::ComputePipelineWithLayout(gpu->vk.device, pipeline_layout_ci, pipeline_ci);
    }

    optix_context = args.optix_context;
    denoiser = std::make_unique<OptiXDenoiser>(optix_context_log_cb, nullptr);

    vk_side_sem = create_external_semaphore(gpu->vk.device, VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT);
    import_semaphore_vk_to_cuda(cuda_side_sem, vk_side_sem, gpu->vk.device,
                                VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT);
    // CUDA keeps its own reference to the semaphore.
    CloseHandle(vk_side_sem.handle);
    vk_side_sem.handle = 0;

    sem_timeline_value = 0;
}

GPUGaussianInteractiveRenderer::~GPUGaussianInteractiveRenderer()
{
    // run() waited for Vulkan; also wait for the last denoise before releasing what CUDA uses.
    cuda_check(cudaDeviceSynchronize());

    if (!denoiser->exit()) {
        get_default_logger().error("Error shutting down the OptiX denoiser.");
    }

    release_cuda_shared_buffer(denoise_color);
    release_cuda_shared_buffer(denoise_albedo);
    release_cuda_shared_buffer(denoise_output);

    cuda_check(cudaDestroyExternalSemaphore(cuda_side_sem));
    vkDestroySemaphore(gpu->vk.device, vk_side_sem.semaphore, nullptr);
}

void GPUGaussianInteractiveRenderer::load_scene(const ks::ConfigArgs &args)
{
    require_task_keys(args, "render_gpu_interactive", {"scene", "camera", "render_width", "render_height", "bounces"});

    // render_width/render_height only request the initial window size. The viewer renders at the swapchain size (see
    // resize()).
    render_width = (uint32_t)args.load_integer("render_width");
    render_height = (uint32_t)args.load_integer("render_height");
    if (args.load_integer("crop_width", 0) > 0 && args.load_integer("crop_height", 0) > 0) {
        get_default_logger().warn("[render_gpu_interactive] Crop is not supported by the interactive viewer; ignored.");
    }
    backdrop = vec3::Zero();
    include_background = true;
    if (args.contains("backdrop")) {
        backdrop = args.load_vec3("backdrop").array();
        include_background = false;
    } else {
        include_background = true;
    }
    bounces = (uint32_t)args.load_integer("bounces");
    clamp_indirect = args.load_float("clamp_indirect", 10.0f);
    bounce_offset = args.load_float("bounce_offset", 0.0f);
    rng_seed = (uint32_t)args.load_integer("rng_seed", 0);
    ignore_light_occlusion = args.load_bool("ignore_light_occlusion", false);

    want_temporal_accumulation = args.load_bool("temporal_accumulation", true);

    denoise = args.load_bool("denoise", true);

    std::string tonemapper_str = args.load_string("tonemapper", "KhronosPbrNeutral");
    if (tonemapper_str == tonemapper_names[TonemapMode::Clamp]) {
        tonemap_mode = TonemapMode::Clamp;
    } else if (tonemapper_str == tonemapper_names[TonemapMode::ACES]) {
        tonemap_mode = TonemapMode::ACES;
    } else if (tonemapper_str == tonemapper_names[TonemapMode::KhronosPbrNeutral]) {
        tonemap_mode = TonemapMode::KhronosPbrNeutral;
    } else {
        get_default_logger().error("Invalid tonemapper name {}. Exiting...", tonemapper_str);
        exit(EXIT_FAILURE);
    }

    const GaussianSceneAsset *scene_asset = args.asset_table().get<GaussianSceneAsset>(args.load_string("scene"));
    if (scene_asset->has_compressed()) {
        get_default_logger().critical("[render_gpu_interactive] Compressed (.gsrc) scenes are CPU-only; render this "
                                      "scene with render_cpu.");
        exit(EXIT_FAILURE);
    }

    light_system.reset(); // It points into the old light_setup.
    light_setup = build_gpu_lights(args, *scene_asset);

    scene = std::make_unique<GPUGaussianScene>();
    scene->rebuild(*scene_asset, light_setup.gaussian_light_index_offset);

    light_system = std::make_unique<GPULightSystem>(light_setup.light_ptrs, std::make_unique<GSRLightParser>(), gpu->vk,
                                                    max_frames_in_flight);
    light_system->update(scene->total_bound);

    camera_ctrl =
        create_camera_controller(args["camera"], (float)render_width / (float)render_height, scene->total_bound);

    // TODO: not really necessary to rebuild this for every scene.
    // light_system should provide a static get_desc_set_layout.
    {
        VkPipelineLayoutCreateInfo pipeline_layout_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        std::vector<VkDescriptorSetLayout> desc_layouts;
        desc_layouts.push_back(forward_renderer_params_block_meta.desc_set_layout);
        auto light_desc_layouts = light_system->get_desc_set_layout();
        desc_layouts.insert(desc_layouts.end(), light_desc_layouts.begin(), light_desc_layouts.end());
        pipeline_layout_ci.pushConstantRangeCount = 1;
        VkPushConstantRange pc_range{};
        pc_range.stageFlags = forward_renderer_megakernel_prog->entry_point_stages[0];
        pc_range.offset = 0;
        pc_range.size = sizeof(ForwardRendererMegaKernelConstants);
        pipeline_layout_ci.pPushConstantRanges = &pc_range;
        pipeline_layout_ci.setLayoutCount = static_cast<uint32_t>(desc_layouts.size());
        pipeline_layout_ci.pSetLayouts = desc_layouts.data();

        VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_ci.stage = forward_renderer_megakernel_prog->get_shader_stage_create_info(0);

        forward_renderer_pipeline = vk::ComputePipelineWithLayout(gpu->vk.device, pipeline_layout_ci, pipeline_ci);
    }

    uint32_t requested_width = render_width;
    uint32_t requested_height = render_height;
    trigger_resize(requested_width, requested_height);
    if (render_width != requested_width || render_height != requested_height) {
        get_default_logger().info(
            "[render_gpu_interactive] Requested {}x{}, but the window is {}x{}; rendering at the window size.",
            requested_width, requested_height, render_width, render_height);
    }
}

void GPUGaussianInteractiveRenderer::resize(uint32_t width, uint32_t height)
{
    GfxApp::resize(width, height);
    // The swapchain takes the surface's actual extent, which can differ from the requested size (e.g. a window larger
    // than the screen). The post pass writes the whole swapchain image, so render at exactly that size.
    render_width = swapchain_extent.width;
    render_height = swapchain_extent.height;
    crop_render_start_x = 0;
    crop_render_start_y = 0;
    crop_render_width = render_width;
    crop_render_height = render_height;
    camera_ctrl.aspect = (float)render_width / (float)render_height;
    // fp32, because the kernel keeps a running average across frames while the camera is still, updated once per
    // frame. Rounded to fp16 after every update, the average gets darker as frames accumulate (as in render_gpu).
    VkFormat render_target_format = VK_FORMAT_R32G32B32A32_SFLOAT;
    VkExtent3D render_target_ext = VkExtent3D(render_width, render_height, 1);

    VkImageViewCreateInfo rt_image_view_create_ci{.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                                                  .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                                  .format = render_target_format,
                                                  .subresourceRange = VkImageSubresourceRange{
                                                      .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                      .baseMipLevel = 0,
                                                      .levelCount = 1,
                                                      .baseArrayLayer = 0,
                                                      .layerCount = 1,
                                                  }};

    render_target = vk::AutoRelease<vk::ImageWithView>(
        gpu->vk.allocator,
        VkImageCreateInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = render_target_format,
                          .extent = render_target_ext,
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                   VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        VMA_MEMORY_USAGE_AUTO, (VmaAllocationCreateFlags)(0), false, rt_image_view_create_ci);

    render_target_denoised = vk::AutoRelease<vk::ImageWithView>(
        gpu->vk.allocator,
        VkImageCreateInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = render_target_format,
                          .extent = render_target_ext,
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT},
        VMA_MEMORY_USAGE_AUTO, (VmaAllocationCreateFlags)(0), false, rt_image_view_create_ci);
    denoised_valid = false;

    denoise_aux_albedo = vk::AutoRelease<vk::ImageWithView>(
        gpu->vk.allocator,
        VkImageCreateInfo{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                          .imageType = VK_IMAGE_TYPE_2D,
                          .format = render_target_format,
                          .extent = render_target_ext,
                          .mipLevels = 1,
                          .arrayLayers = 1,
                          .samples = VK_SAMPLE_COUNT_1_BIT,
                          .tiling = VK_IMAGE_TILING_OPTIMAL,
                          .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT},
        VMA_MEMORY_USAGE_AUTO, (VmaAllocationCreateFlags)(0), false, rt_image_view_create_ci);

    // Denoiser buffers: tightly packed float4 pixels, the render targets' format. GfxApp::resize waited for Vulkan;
    // CUDA's last denoise finished before Vulkan's wait on it, but synchronize anyway before releasing the old mappings.
    cuda_check(cudaDeviceSynchronize());
    VkDeviceSize pixel_bytes = (VkDeviceSize)render_width * render_height * sizeof(float[4]);
    for (CudaSharedBuffer *b : {&denoise_color, &denoise_albedo, &denoise_output}) {
        release_cuda_shared_buffer(*b);
        *b = create_cuda_shared_buffer(gpu->vk.allocator, pixel_bytes);
    }

    bool ret = false;
    ret = denoiser->exit();
    if (!ret) {
        get_default_logger().error("Error shutting down the OptiX denoiser. Exiting...");
        exit(EXIT_FAILURE);
    }

    // TODO: more advanced modes.
    constexpr bool guide_albedo = true;
    constexpr bool guide_normal = false;
    constexpr bool upscale2x = false;
    constexpr bool temporal_mode = false;
    constexpr bool denoise_alpha = false;
    constexpr unsigned int tile_width = 0, tile_height = 0;
    ret = denoiser->init(optix_context, CUstream(0), render_width, render_height, tile_width, tile_height, upscale2x,
                         guide_albedo, guide_normal, temporal_mode, denoise_alpha);
    if (!ret) {
        get_default_logger().error("Error init OptiX denoiser. Exiting...");
        exit(EXIT_FAILURE);
    }

    // TODO: improve this.
    spp_accumulate_curr = 0;
}

void GPUGaussianInteractiveRenderer::early_update()
{
    //
    interrupt_temporal_accumulation = false;
}

void GPUGaussianInteractiveRenderer::update_imgui()
{
    if (ImGui::Begin("Menu")) {
        ImGui::TextUnformatted("Middle drag: orbit");
        ImGui::TextUnformatted("Shift + middle drag: pan");
        ImGui::TextUnformatted("Wheel: zoom");
        ImGui::Spacing();

        int window_width, window_height;
        glfwGetFramebufferSize(window, &window_width, &window_height);
        float delta_time_ms = std::chrono::duration<float, std::milli>(curr_time - prev_time).count();
        ImGui::Text("[%d x %d] [%.1f ms / %.1f fps]", window_width, window_height, delta_time_ms,
                    1000.0f / delta_time_ms);

        ImGui::PushItemWidth(100.0f);
        {
            std::array<char, 64> buf;
            sprintf(buf.data(), "%u", spp_per_frame);
            if (ImGui::InputText("Samples Per Frame", buf.data(), buf.size(),
                                 ImGuiInputTextFlags_CharsDecimal | ImGuiInputTextFlags_AutoSelectAll |
                                     ImGuiInputTextFlags_EnterReturnsTrue)) {
                spp_per_frame = std::atoi(buf.data());
                spp_per_frame = std::clamp(spp_per_frame, 1u, 64u);
                interrupt_temporal_accumulation = true;
            }
        }
        {
            std::array<char, 64> buf;
            sprintf(buf.data(), "%u", spp_accumulate_target);
            if (ImGui::InputText("Target Samples", buf.data(), buf.size(),
                                 ImGuiInputTextFlags_CharsDecimal | ImGuiInputTextFlags_AutoSelectAll |
                                     ImGuiInputTextFlags_EnterReturnsTrue)) {
                spp_accumulate_target = std::atoi(buf.data());
                spp_accumulate_target = std::clamp(spp_accumulate_target, 1u, 32768u);
                interrupt_temporal_accumulation = true;
            }
        }
        ImGui::PopItemWidth();
        ImGui::Checkbox("Temporal Accumulation", &want_temporal_accumulation);
        ImGui::Text("Accumulated Sample: %u / %u", spp_accumulate_curr, spp_accumulate_target);

        int b = (int)bounces;
        if (ImGui::SliderInt("Bounces", &b, 1, 8)) {
            bounces = (uint32_t)b;
            interrupt_temporal_accumulation = true;
        }

        ImGui::Checkbox("Denoise", &denoise);

        ImGui::Combo("Tonemapper", (int *)&tonemap_mode, tonemapper_names, IM_ARRAYSIZE(tonemapper_names));
    }
    ImGui::End();
}

void GPUGaussianInteractiveRenderer::update()
{
    camera = camera_ctrl.get_camera();

    enable_temporal_accumulation = want_temporal_accumulation && !interrupt_temporal_accumulation;
    if (!enable_temporal_accumulation) {
        spp_accumulate_curr = 0;
    }
}

void GPUGaussianInteractiveRenderer::key_callback(int key, int scancode, int action, int mods)
{
    //
}

void GPUGaussianInteractiveRenderer::scroll_callback(double xoffset, double yoffset)
{
    camera_ctrl.zoom(yoffset);
    interrupt_temporal_accumulation = true;
}

void GPUGaussianInteractiveRenderer::cursor_position_callback(double xpos, double ypos)
{
    last_mouse_pos = mouse_pos;
    mouse_pos = {(float)xpos, (float)ypos};
    vec2 mouse_movement = mouse_pos && last_mouse_pos ? mouse_pos.value() - last_mouse_pos.value() : vec2(0.0f, 0.0f);

    int window_width, window_height;
    glfwGetFramebufferSize(window, &window_width, &window_height);
    mouse_movement /= ((window_width + window_height) / 2);

    if (!ImGui::GetIO().WantCaptureMouse && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS) {
        if (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) {
            camera_ctrl.pan(mouse_movement.x(), mouse_movement.y());
        } else {
            camera_ctrl.orbit(mouse_movement.x(), mouse_movement.y());
        }

        interrupt_temporal_accumulation = true;
    }
}

void GPUGaussianInteractiveRenderer::mouse_button_callback(int button, int action, int mods)
{
    //
}

void GPUGaussianInteractiveRenderer::encode_cmds()
{
    // write descriptor
    // map, upload
    // encode
    {
        vk::ParameterWriteArray write_array;

        forward_renderer_params_block[curr_frame_in_flight_index].write_image(
            "render_target",
            VkDescriptorImageInfo{.imageView = render_target->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
            write_array);

        forward_renderer_params_block[curr_frame_in_flight_index].write_image(
            "denoise_aux_albedo",
            VkDescriptorImageInfo{.imageView = denoise_aux_albedo->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
            write_array);

        write_array.update_writes(gpu->vk.device);
    }

    {
        vk::ParameterWriteArray write_array;
        if (!denoise) {

            post_param_block[curr_frame_in_flight_index].write_image(
                "input",
                VkDescriptorImageInfo{.imageView = render_target->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
                write_array);
        } else {
            post_param_block[curr_frame_in_flight_index].write_image(
                "input",
                VkDescriptorImageInfo{.imageView = render_target_denoised->view, .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
                write_array);
        }
        post_param_block[curr_frame_in_flight_index].write_image(
            "output",
            VkDescriptorImageInfo{.imageView = swapchain_image_views[curr_swapchain_image_index],
                                  .imageLayout = VK_IMAGE_LAYOUT_GENERAL},
            write_array);
        write_array.update_writes(gpu->vk.device);
    }

    VkCommandBuffer cb = acquire_cb();
    VkCommandBufferBeginInfo begin_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vk::vk_check(vkBeginCommandBuffer(cb, &begin_info));

    if (render_main(cb)) {
        denoised_valid = false;
    }

    // Once the accumulation has converged, keep showing the last denoised image instead of denoising it again.
    if (denoise && !denoised_valid) {
        // The current cb will be submitted inside and we will return a new cb.
        cb = render_denoise(cb);
        denoised_valid = true;
    }

    render_post(cb);

    vk::vk_check(vkEndCommandBuffer(cb));

    has_output_to_swapchain = true;
}

bool GPUGaussianInteractiveRenderer::render_main(VkCommandBuffer cb)
{
    bool do_render = (enable_temporal_accumulation && spp_accumulate_curr < spp_accumulate_target) ||
                     (!enable_temporal_accumulation);
    if (!do_render) {
        return false;
    }
    uint32_t spp_interval_start = enable_temporal_accumulation ? spp_accumulate_curr : 0;

    light_system->upload(curr_frame_in_flight_index, cb);

    gpu->vk.allocator->map(*forward_renderer_uniforms[curr_frame_in_flight_index], true, [&](std::byte *ptr) {
        ForwardRendererParamsUniforms &uniforms = *reinterpret_cast<ForwardRendererParamsUniforms *>(ptr);
        copy_camera_data_to_gpu(camera, uniforms.camera);

        uniforms.full_render_width = (uint32_t)render_width;
        uniforms.full_render_height = (uint32_t)render_height;
        uniforms.crop_start_x = (uint32_t)crop_render_start_x;
        uniforms.crop_start_y = (uint32_t)crop_render_start_y;
        uniforms.crop_width = (uint32_t)crop_render_width;
        uniforms.crop_height = (uint32_t)crop_render_height;

        uniforms.bounces = (uint32_t)bounces;
        uniforms.spp = enable_temporal_accumulation ? spp_accumulate_target : spp_per_frame;
        uniforms.spp_interval_start = spp_interval_start;
        uniforms.spp_interval_end = spp_interval_start + spp_per_frame;
        uniforms.rng_seed = (uint32_t)rng_seed;

        uniforms.clamp_indirect = clamp_indirect;
        uniforms.bounce_offset = bounce_offset;
        uniforms.ignore_light_occlusion = ignore_light_occlusion;
        uniforms.include_background = include_background;
        uniforms.backdrop = backdrop;
        // Always accumulate the albedo guide, so Denoise can be switched on without restarting the accumulation.
        uniforms.output_denoise_aux = true;
    });
    forward_renderer_uniforms[curr_frame_in_flight_index]->upload(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    gpu->vk.allocator->map(*gaussian_scene_constants[curr_frame_in_flight_index], true, [&](std::byte *ptr) {
        GPUGaussianSceneConstants &constants = *reinterpret_cast<GPUGaussianSceneConstants *>(ptr);
        constants = scene->get_constants();
    });
    gaussian_scene_constants[curr_frame_in_flight_index]->upload(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, forward_renderer_pipeline.pipeline);

    std::vector<VkDescriptorSet> desc_sets;
    desc_sets.push_back(forward_renderer_params_block[curr_frame_in_flight_index].desc_set);
    auto light_desc_sets = light_system->get_desc_set(curr_frame_in_flight_index);
    desc_sets.insert(desc_sets.end(), light_desc_sets.begin(), light_desc_sets.end());

    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, forward_renderer_pipeline.layout, 0,
                            (uint32_t)desc_sets.size(), desc_sets.data(), 0, nullptr);
    ForwardRendererMegaKernelConstants pc;
    pc.params = forward_renderer_uniforms[curr_frame_in_flight_index]->dest.address;
    pc.scene = gaussian_scene_constants[curr_frame_in_flight_index]->dest.address;
    pc.materials = scene->material_buf->address;
    vkCmdPushConstants(cb, forward_renderer_pipeline.layout, forward_renderer_megakernel_prog->entry_point_stages[0], 0,
                       sizeof(ForwardRendererMegaKernelConstants), &pc);

    {
        // The kernel accumulates into the previous frames' samples, so start from UNDEFINED (contents may be
        // discarded) only when the accumulation restarts. Otherwise the images are in GENERAL, where every frame leaves
        // them. Also wait for earlier frames' accesses (accumulation, denoiser copies, post pass).
        std::array<VkImageMemoryBarrier, 2> rt_to_general;
        rt_to_general[0] = VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            .oldLayout = spp_interval_start == 0 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,

            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = render_target->image,
            .subresourceRange =
                VkImageSubresourceRange{
                    .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                    .baseMipLevel = 0,
                    .levelCount = 1,
                    .baseArrayLayer = 0,
                    .layerCount = 1,
                },
        };
        rt_to_general[1] = rt_to_general[0];
        rt_to_general[1].image = denoise_aux_albedo->image;
        vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VkDependencyFlags(0), {}, {}, rt_to_general);
    }

    vk::dispatch_compute<16, 16, 1>(cb, arr3u{render_width, render_height, 1});

    spp_accumulate_curr += spp_per_frame;
    return true;
}

VkCommandBuffer GPUGaussianInteractiveRenderer::render_denoise(VkCommandBuffer cb)
{
    const VkImageSubresourceRange color_range{
        .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
        .baseMipLevel = 0,
        .levelCount = 1,
        .baseArrayLayer = 0,
        .layerCount = 1,
    };
    // Whole image <-> tightly packed buffer.
    const VkBufferImageCopy region{
        .bufferOffset = 0,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource =
            VkImageSubresourceLayers{
                .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                .mipLevel = 0,
                .baseArrayLayer = 0,
                .layerCount = 1,
            },
        .imageOffset = VkOffset3D(0, 0, 0),
        .imageExtent = VkExtent3D(render_width, render_height, 1),
    };

    // 1. Copy render_target and denoise_aux_albedo into the denoiser input buffers, then return them to GENERAL.
    // CUDA is done with these buffers from earlier frames: each frame that denoised waited for CUDA in its final
    // submit, and that wait also holds back all later submissions. The memory barrier orders these copies after the
    // earlier frames' copies explicitly (the validation layer cannot see the chain through CUDA).
    {
        VkMemoryBarrier after_earlier_copies{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                             .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                             .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT};
        std::array<VkImageMemoryBarrier, 2> to_transfer_src;
        to_transfer_src[0] = VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = render_target->image,
            .subresourceRange = color_range,
        };
        to_transfer_src[1] = to_transfer_src[0];
        to_transfer_src[1].image = denoise_aux_albedo->image;
        vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VkDependencyFlags(0), {&after_earlier_copies, 1}, {},
                             to_transfer_src);
    }
    vkCmdCopyImageToBuffer(cb, render_target->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           denoise_color.buffer->buffer, 1, &region);
    vkCmdCopyImageToBuffer(cb, denoise_aux_albedo->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           denoise_albedo.buffer->buffer, 1, &region);
    {
        std::array<VkImageMemoryBarrier, 2> to_general;
        to_general[0] = VkImageMemoryBarrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_NONE, // The copies only read.
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = render_target->image,
            .subresourceRange = color_range,
        };
        to_general[1] = to_general[0];
        to_general[1].image = denoise_aux_albedo->image;
        vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VkDependencyFlags(0), {}, {}, to_general);
    }
    vk::vk_check(vkEndCommandBuffer(cb));

    // 2. Submit what we have and signal CUDA. CUDA denoises into denoise_output and signals back; the frame's final
    // submit waits for that.
    VkSemaphoreSubmitInfo signal_semaphore{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = vk_side_sem.semaphore,
        .value = ++sem_timeline_value,
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    };
    submit_intermediate({&signal_semaphore, 1});

    auto float4_image = [&](CUdeviceptr data) {
        OptixImage2D image = {};
        image.data = data;
        image.format = OPTIX_PIXEL_FORMAT_FLOAT4;
        image.width = render_width;
        image.height = render_height;
        image.pixelStrideInBytes = sizeof(float[4]);
        image.rowStrideInBytes = sizeof(float[4]) * render_width;
        return image;
    };
    OptiXDenoiser::InputData indata;
    indata.color = float4_image(denoise_color.cuda_ptr);
    indata.albedo = float4_image(denoise_albedo.cuda_ptr);
    indata.normal = {};
    indata.flow = {};
    indata.flowtrust = {};
    OptiXDenoiser::OutputData outdata;
    outdata.color = float4_image(denoise_output.cuda_ptr);

    cudaExternalSemaphoreWaitParams wait_params = {};
    wait_params.flags = 0;
    wait_params.params.fence.value = sem_timeline_value;
    cuda_check(cudaWaitExternalSemaphoresAsync(&cuda_side_sem, &wait_params, 1, CUstream(0)));

    if (!denoiser->denoise(outdata, indata, CUstream(0))) {
        fprintf(stderr, "Error during denoising\n");
        exit(1);
    }

    cudaExternalSemaphoreSignalParams signal_params = {};
    signal_params.flags = 0;
    signal_params.params.fence.value = ++sem_timeline_value;
    cuda_check(cudaSignalExternalSemaphoresAsync(&cuda_side_sem, &signal_params, 1, CUstream(0)));

    // Note: the validation layer can't see CUDA's signal on the timeline semaphore, so it warns that the present may
    // wait forever. That is a false positive (the frame would hang otherwise). Validation is off by default (-v 0).
    app_wait_semaphores.push_back(VkSemaphoreSubmitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        .semaphore = vk_side_sem.semaphore,
        .value = sem_timeline_value,
        .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
    });

    // 3. Continue in a new command buffer: copy the result into render_target_denoised for the post pass.
    cb = acquire_cb();
    VkCommandBufferBeginInfo begin_info{.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vk::vk_check(vkBeginCommandBuffer(cb, &begin_info));
    {
        // Fully overwritten, so the old contents can be discarded. Wait for earlier post passes that read it.
        VkImageMemoryBarrier to_transfer_dst{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_NONE,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = render_target_denoised->image,
            .subresourceRange = color_range,
        };
        vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VkDependencyFlags(0), {}, {}, {&to_transfer_dst, 1});
    }
    vkCmdCopyBufferToImage(cb, denoise_output.buffer->buffer, render_target_denoised->image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    {
        VkImageMemoryBarrier to_general{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = render_target_denoised->image,
            .subresourceRange = color_range,
        };
        vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VkDependencyFlags(0), {}, {}, {&to_general, 1});
    }

    return cb;
}

void GPUGaussianInteractiveRenderer::render_post(VkCommandBuffer cb)
{
    VkImageMemoryBarrier swapchain_to_general =
        VkImageMemoryBarrier{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                             .srcAccessMask = VK_ACCESS_NONE,
                             .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                             .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                             .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                             .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                             .image = swapchain_images[curr_swapchain_image_index],
                             .subresourceRange = VkImageSubresourceRange{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                                         .baseMipLevel = 0,
                                                                         .levelCount = VK_REMAINING_MIP_LEVELS,
                                                                         .baseArrayLayer = 0,
                                                                         .layerCount = 1}};

    // Without denoising, the input is render_target, just written by the megakernel. (The compute stage also chains
    // the swapchain layout transition after the acquire semaphore wait.)
    VkMemoryBarrier input_ready{.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};

    vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         (VkDependencyFlags)(0), {&input_ready, 1}, {}, {&swapchain_to_general, 1});

    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, post_pipeline.pipeline);
    std::array<VkDescriptorSet, 1> desc_sets = {post_param_block[curr_frame_in_flight_index].desc_set};
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, post_pipeline.layout, 0, (uint32_t)desc_sets.size(),
                            desc_sets.data(), 0, nullptr);
    PostKernelPushConstants pc;
    pc.tonemap_mode = tonemap_mode;
    vkCmdPushConstants(cb, post_pipeline.layout, post_kernel_prog->entry_point_stages[0], 0,
                       sizeof(PostKernelPushConstants), &pc);

    vk::dispatch_compute<32, 32, 1>(cb, arr3u{swapchain_extent.width, swapchain_extent.height, 1});

    VkImageMemoryBarrier swapchain_to_color_att{.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                                .srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                                .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
                                                .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                .image = swapchain_images[curr_swapchain_image_index],
                                                .subresourceRange =
                                                    VkImageSubresourceRange{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                                                                            .baseMipLevel = 0,
                                                                            .levelCount = VK_REMAINING_MIP_LEVELS,
                                                                            .baseArrayLayer = 0,
                                                                            .layerCount = 1}};

    vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         (VkDependencyFlags)(0), {}, {}, {&swapchain_to_color_att, 1});
}

void render_gpu_interactive(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    get_default_logger().info("[render_gpu_interactive] The interactive viewer is experimental.");

    CUcontext cu_ctx = nullptr; // zero means take the current context
    if (optixInit()) {
        fprintf(stderr, "OptiX initialization failed\n");
        exit(EXIT_FAILURE);
    }

    OptixDeviceContext optix_context;
    OptixDeviceContextOptions co = {};
    co.logCallbackFunction = &optix_context_log_cb;
    co.logCallbackLevel = 4;
    if (optixDeviceContextCreate(cu_ctx, &co, &optix_context)) {
        fprintf(stderr, "OptiX device context creation failed\n");
        exit(EXIT_FAILURE);
    }

    constexpr uint32_t init_render_width = 1280;
    constexpr uint32_t init_render_height = 720;

    GPUGaussianInteractiveRendererArgs renderer_args;
    renderer_args.base.app_name = "GSR Viewer (experimental)";
    renderer_args.base.gpu_context = &get_gpu_context();

    renderer_args.base.window_width = init_render_width;
    renderer_args.base.window_height = init_render_height;
    renderer_args.base.swapchain_image_usage = VK_IMAGE_USAGE_STORAGE_BIT;
    renderer_args.base.swapchain_image_format = VK_FORMAT_B8G8R8A8_UNORM;
    renderer_args.render_width = init_render_width;
    renderer_args.render_height = init_render_height;
    renderer_args.optix_context = optix_context;

    {
        GPUGaussianInteractiveRenderer renderer(renderer_args);
        renderer.load_scene(args);
        renderer.run();
    }
    optixDeviceContextDestroy(optix_context);
}
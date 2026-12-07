#include "gaussian_gpu.h"
#include "gaussian.h"
#include "hybrid_kd_tree.h"
#include "ks/config.h"
#include "ks/gpu/ksvk.h"
#include "ks/gpu/light.h"
#include "ks/log_util.h"
#include "ks/maths.h"
#include "ks/parallel.h"
#include "offline_denoiser_wrapper.h"
#include "tasks.h"

using namespace ks;

BuildKdTreeResult build_and_upload_kd_tree(std::span<const ks::AABB3> prim_bounds, ks::AABB3 total_bound)
{
    auto &gpu = get_gpu_context();

    uint32_t num_prims = (uint32_t)prim_bounds.size();

    hykd::HybridKdTreeBuilder builder(
        std::span<const ksc::AABB3>(reinterpret_cast<const ksc::AABB3 *>(prim_bounds.data()), prim_bounds.size()),
        reinterpret_cast<const ksc::AABB3 &>(total_bound));
    BuildKdTreeResult ret;
    ret.n_nodes = builder.n_nodes;
    ret.n_prim_refs = builder.n_prim_refs;
    ret.kd_tree_storage = builder.compact_storage;

    gpu.vk.allocator->stage_session([&](vk::Allocator &self) {
        ret.kd_tree_storage_buf = vk::AutoRelease<vk::Buffer>(
            gpu.vk.allocator,
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            },
            VMA_MEMORY_USAGE_AUTO, VmaAllocationCreateFlags(0), false, ret.kd_tree_storage);
    });

    return ret;
}

void save_gpu_readback_image(const fs::path &save_path, const vk::Image &read_back_image, VkFormat format,
                             VkExtent3D extent, vk::Allocator &allocator, VkDevice device)
{
    ASSERT(format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_R16G16B16A16_SFLOAT ||
           format == VK_FORMAT_R32G32B32A32_SFLOAT);
    bool is_ldr = (format == VK_FORMAT_R8G8B8A8_UNORM);
    bool is_half = (format == VK_FORMAT_R16G16B16A16_SFLOAT);

    std::vector<std::byte> per_row_access_cpu_buf;
    vk::access_gpu_readback_dst_image(
        read_back_image, format, extent, allocator, device,
        [&](std::byte *ptr) {
            //
            if (is_ldr) {
                ks::save_to_png(ptr, extent.width, extent.height, 4, save_path);
            } else {
                ks::save_to_exr(ptr, is_half, extent.width, extent.height, 4, save_path);
            }
        },
        [&](uint32_t row, std::byte *ptr) {
            size_t element_size = vkuFormatElementSize(format);
            if (per_row_access_cpu_buf.empty()) {
                per_row_access_cpu_buf.resize((extent.width * extent.height * element_size));
            }
            std::copy_n(ptr, element_size * extent.width,
                        per_row_access_cpu_buf.begin() + (element_size * (row * extent.width)));
        });
    if (!per_row_access_cpu_buf.empty()) {
        if (is_ldr) {
            ks::save_to_png(per_row_access_cpu_buf.data(), extent.width, extent.height, 4, save_path);
        } else {
            ks::save_to_exr(per_row_access_cpu_buf.data(), is_half, extent.width, extent.height, 4, save_path);
        }
    }
}

// Read back a VK_FORMAT_R32G32B32A32_SFLOAT readback image into a tightly-packed
// host FLOAT4 buffer (width*height*4 floats).
static void readback_float4_image(const vk::Image &read_back_image, VkExtent3D extent, vk::Allocator &allocator,
                                  VkDevice device, std::vector<float> &out)
{
    const size_t n = (size_t)extent.width * extent.height * 4;
    out.resize(n);
    vk::access_gpu_readback_dst_image(
        read_back_image, VK_FORMAT_R32G32B32A32_SFLOAT, extent, allocator, device,
        [&](std::byte *ptr) { std::copy_n(reinterpret_cast<const float *>(ptr), n, out.begin()); },
        [&](uint32_t row, std::byte *ptr) {
            const size_t row_count = (size_t)extent.width * 4;
            std::copy_n(reinterpret_cast<const float *>(ptr), row_count, out.begin() + (size_t)row * row_count);
        });
}

void GPUGaussianScene::rebuild(const GaussianSceneAsset &scene_asset, int light_index_offset)
{
    ASSERT(!scene_asset.has_compressed(),
           "The GPU path requires an uncompressed asset; compressed .gsrc scenes are CPU-only.");

    auto &gpu = get_gpu_context();

    uint32_t num_prims = scene_asset.gaussians.size();
    total_bound = AABB3();
    spin_lock total_bound_lock; // Spin lock should be ok for this small critical section.
    parallel_for(
        num_prims,
        [&](uint32_t index) {
            const AABB3 &b = scene_asset.gaussians[index].bound;
            ASSERT(b.min.allFinite() && b.max.allFinite() && !b.isEmpty());
            //
            {
                spin_lock::scoped_lock lock(total_bound_lock);
                total_bound.expand(b);
            }
        },
        (uint32_t)64);

    struct MortonWithIndex
    {
        uint32_t morton;
        uint32_t idx;
    };
    std::vector<MortonWithIndex> mortons(num_prims);
    parallel_for(num_prims, [&](uint32_t index) {
        mortons[index].idx = index;
        vec3 offset = total_bound.offset(scene_asset.gaussians[index].mu);
        uint32_t quantized[3];
        for (int i = 0; i < 3; ++i) {
            quantized[i] = (uint32_t)std::clamp((uint32_t)std::floor(offset[i] * 1024.0f), 0u, 1024u - 1u);
        }
        mortons[index].morton = encode_morton_3(quantized[0], quantized[1], quantized[2]);
    });
    std::sort(mortons.begin(), mortons.end(),
              [](const MortonWithIndex &a, const MortonWithIndex &b) { return a.morton < b.morton; });

    std::vector<ks::AABB3> primitive_bounds(num_prims);
    // Bounds in Morton order, for the kd-tree builder.
    parallel_for(
        num_prims,
        [&](uint32_t index) {
            auto &b = primitive_bounds[index];
            uint32_t sorted_index = mortons[index].idx;

            b.min.x() = scene_asset.gaussians[sorted_index].bound.min.x();
            b.min.y() = scene_asset.gaussians[sorted_index].bound.min.y();
            b.min.z() = scene_asset.gaussians[sorted_index].bound.min.z();
            b.max.x() = scene_asset.gaussians[sorted_index].bound.max.x();
            b.max.y() = scene_asset.gaussians[sorted_index].bound.max.y();
            b.max.z() = scene_asset.gaussians[sorted_index].bound.max.z();
        },
        (uint32_t)64);

    auto kd_build_start = std::chrono::steady_clock::now();
    auto build_ret = build_and_upload_kd_tree(primitive_bounds, total_bound);
    auto kd_build_end = std::chrono::steady_clock::now();
    std::chrono::duration<float> kd_build_duration = kd_build_end - kd_build_start;
    get_default_logger().info(
        "[GPUGaussianScene] kd tree has [{}] nodes, [{}] prim refs; construction took [{:.4f}] sec. ",
        build_ret.n_nodes, build_ret.n_prim_refs, kd_build_duration.count());
    kd_tree_storage = std::move(build_ret.kd_tree_storage);
    kd_tree_storage_buf = std::move(build_ret.kd_tree_storage_buf);

    std::vector<GPUGaussianData> primitives_src(num_prims);
    std::vector<GPUGaussianMaterialData> materials_src(num_prims);
    // Repack into the GPU layouts, in Morton order.
    parallel_for(
        num_prims,
        [&](uint32_t index) {
            GPUGaussianData &p = primitives_src[index];
            GPUGaussianMaterialData &m = materials_src[index];
            uint32_t sorted_index = mortons[index].idx;

            quat q;
            q.w() = scene_asset.decomposed.rotation[sorted_index][0];
            q.x() = scene_asset.decomposed.rotation[sorted_index][1];
            q.y() = scene_asset.decomposed.rotation[sorted_index][2];
            q.z() = scene_asset.decomposed.rotation[sorted_index][3];
            mat3 Rt = q.toRotationMatrix().transpose();
            for (uint32_t r = 0; r < 3; ++r) {
                for (uint32_t c = 0; c < 3; ++c) {
                    p.Rt[3 * r + c] = Rt(r, c);
                }
            }
            p.Sinv[0] = 1.0f / scene_asset.decomposed.scale[sorted_index].x();
            p.Sinv[1] = 1.0f / scene_asset.decomposed.scale[sorted_index].y();
            p.Sinv[2] = 1.0f / scene_asset.decomposed.scale[sorted_index].z();
            p.mu[0] = scene_asset.gaussians[sorted_index].mu[0];
            p.mu[1] = scene_asset.gaussians[sorted_index].mu[1];
            p.mu[2] = scene_asset.gaussians[sorted_index].mu[2];
            p.normalization_factor = scene_asset.gaussians[sorted_index].normalization_factor;
            p.magnitude = scene_asset.gaussians[sorted_index].intensity_scale;
            p.alpha_type = scene_asset.gaussians[sorted_index].alpha_type;

            m.basecolor = scene_asset.materials[sorted_index].closure.basecolor;
            m.roughness = scene_asset.materials[sorted_index].closure.roughness;
            m.ax = m.ay = std::clamp(sqr(m.roughness), 0.001f, 1.0f);

            m.metallic = scene_asset.materials[sorted_index].closure.metallic;
            m.ior = scene_asset.materials[sorted_index].closure.ior;
            m.specular_r0_mul = scene_asset.materials[sorted_index].closure.specular_r0_mul;
            m.specular_trans = scene_asset.materials[sorted_index].closure.specular_trans;
            m.diffuse_trans = scene_asset.materials[sorted_index].closure.diffuse_trans;
            m.diffuse_trans_fwd = scene_asset.materials[sorted_index].closure.diffuse_trans_fwd;

            m.S_xx = scene_asset.materials[sorted_index].sggx.S_xx;
            m.S_xy = scene_asset.materials[sorted_index].sggx.S_xy;
            m.S_yy = scene_asset.materials[sorted_index].sggx.S_yy;
            m.S_xz = scene_asset.materials[sorted_index].sggx.S_xz;
            m.S_yz = scene_asset.materials[sorted_index].sggx.S_yz;
            m.S_zz = scene_asset.materials[sorted_index].sggx.S_zz;

            for (uint32_t r = 0; r < 3; ++r) {
                for (uint32_t c = 0; c < 3; ++c) {
                    m.sggx_eigen_vectors[3 * r + c] = scene_asset.materials[sorted_index].sggx_eigen_vectors(r, c);
                }
            }
            m.sggx_sigma2 = scene_asset.materials[sorted_index].sggx_sigma2;

            int light_index = scene_asset.materials[sorted_index].light_index;
            m.light_index = light_index >= 0 ? light_index + light_index_offset : light_index;
        },
        (uint32_t)64);

    gpu.vk.allocator->stage_session([&](vk::Allocator &self) {
        prim_buf = vk::AutoRelease<vk::Buffer>(
            gpu.vk.allocator,
            VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
            VMA_MEMORY_USAGE_AUTO, (VmaAllocationCreateFlags)0, false, primitives_src);
        material_buf = vk::AutoRelease<vk::Buffer>(
            gpu.vk.allocator,
            VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                               .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT},
            VMA_MEMORY_USAGE_AUTO, (VmaAllocationCreateFlags)0, false, materials_src);

        kd_tree_storage_buf = vk::AutoRelease<vk::Buffer>(
            gpu.vk.allocator,
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
            },
            VMA_MEMORY_USAGE_AUTO, VmaAllocationCreateFlags(0), false, kd_tree_storage);
    });
}

GPULightSetup build_gpu_lights(const ks::ConfigArgs &args, const GaussianSceneAsset &scene_asset)
{
    GPULightSetup setup;
    if (args.contains("sky")) {
        setup.sky = create_equal_area_sky_light(args["sky"]);
        setup.light_ptrs.lights.push_back(setup.sky.get());
    }
    if (args.contains("light")) {
        int n_lights = args["light"].array_size();
        setup.lights.resize(n_lights);
        for (int i = 0; i < n_lights; ++i) {
            setup.lights[i] = create_light(args["light"][i]);
            setup.light_ptrs.lights.push_back(setup.lights[i].get());
        }
    }
    // Emissive Gaussians (self emission) come last. Their material light_index counts from 0 within the asset.
    setup.gaussian_light_index_offset = (int)setup.light_ptrs.lights.size();
    for (const GaussianLight &gl : scene_asset.lights) {
        setup.light_ptrs.lights.push_back(&gl);
    }
    return setup;
}

void render_gpu(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    require_task_keys(args, "render_gpu", {"scene", "camera", "render_width", "render_height", "bounces", "spp"});

    auto &gpu = get_gpu_context();
    SlangProgramBuilder prog_builder(*gpu.slang_session, gpu.vk.device, {"gsr.slang"});
    auto forward_renderer_megakernel_prog = prog_builder.build_program({"forward_renderer_megakernel"});

    const GaussianSceneAsset *scene_asset = args.asset_table().get<GaussianSceneAsset>(args.load_string("scene"));
    if (scene_asset->has_compressed()) {
        get_default_logger().critical(
            "[render_gpu] Compressed (.gsrc) scenes are CPU-only; render this scene with render_cpu.");
        std::exit(EXIT_FAILURE);
    }

    std::unique_ptr<Camera> camera = create_camera(args["camera"]);
    uint32_t render_width = (uint32_t)args.load_integer("render_width");
    uint32_t render_height = (uint32_t)args.load_integer("render_height");
    uint32_t crop_start_x = (uint32_t)args.load_integer("crop_start_x", 0);
    uint32_t crop_start_y = (uint32_t)args.load_integer("crop_start_y", 0);
    uint32_t crop_width = (uint32_t)args.load_integer("crop_width", 0);
    uint32_t crop_height = (uint32_t)args.load_integer("crop_height", 0);
    uint32_t crop_render_start_x = 0;
    uint32_t crop_render_start_y = 0;
    uint32_t crop_render_width = render_width;
    uint32_t crop_render_height = render_height;
    if (crop_width > 0 && crop_height > 0) {
        crop_render_start_x = std::min(crop_start_x, render_width);
        crop_render_start_y = std::min(crop_start_y, render_height);
        crop_render_width = std::min(crop_width, render_width - crop_render_start_x);
        crop_render_height = std::min(crop_height, render_height - crop_render_start_y);
    }
    uint32_t spp = (uint32_t)args.load_integer("spp");
    uint32_t spp_prog_interval = (uint32_t)args.load_integer("spp_prog_interval", 32);
    vec3 backdrop = vec3::Zero();
    bool include_background = true;
    if (args.contains("backdrop")) {
        backdrop = args.load_vec3("backdrop").array();
        include_background = false;
    } else {
        include_background = true;
    }
    uint32_t bounces = (uint32_t)args.load_integer("bounces");
    float clamp_indirect = args.load_float("clamp_indirect", 10.0f);
    float bounce_offset = args.load_float("bounce_offset", 0.0f);
    uint32_t rng_seed = (uint32_t)args.load_integer("rng_seed", 0);
    bool ignore_light_occlusion = args.load_bool("ignore_light_occlusion", false);
    bool output_denoise_aux = args.load_bool("denoise", true);

    uint32_t max_frames_in_flight = 2;

    GPULightSetup light_setup = build_gpu_lights(args, *scene_asset);

    GPUGaussianScene gpu_scene;
    gpu_scene.rebuild(*scene_asset, light_setup.gaussian_light_index_offset);

    std::unique_ptr<GPULightSystem> light_system;
    light_system = std::make_unique<GPULightSystem>(light_setup.light_ptrs, std::make_unique<GSRLightParser>(), gpu.vk,
                                                    max_frames_in_flight);
    light_system->update(gpu_scene.total_bound);

    // fp32, because the kernel keeps a running average that it updates once per dispatch, and each sample is its own
    // dispatch (see the render loop). Rounded to fp16 after every sample, the average gets darker as samples
    // accumulate (about 2% at 256 spp).
    VkFormat render_target_format = VK_FORMAT_R32G32B32A32_SFLOAT;
    VkExtent3D render_target_ext = VkExtent3D(render_width, render_height, 1);
    VkImageCreateInfo rt_image_create_ci{.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                                         .imageType = VK_IMAGE_TYPE_2D,
                                         .format = render_target_format,
                                         .extent = render_target_ext,
                                         .mipLevels = 1,
                                         .arrayLayers = 1,
                                         .samples = VK_SAMPLE_COUNT_1_BIT,
                                         .tiling = VK_IMAGE_TILING_OPTIMAL,
                                         .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                                  VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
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
    vk::AutoRelease<vk::ImageWithView> render_target(gpu.vk.allocator, rt_image_create_ci, VMA_MEMORY_USAGE_AUTO,
                                                     (VmaAllocationCreateFlags)(0), false, rt_image_view_create_ci);

    // Plain host-visible readback images. The denoiser goes through a host round trip (OfflineDenoiser), so nothing
    // here needs to be exported to CUDA.
    vk::AutoRelease<vk::Image> render_target_readback =
        create_gpu_readback_dst_image(gpu.vk.allocator, render_target_ext, 1, 1, render_target_format,
                                      VkImageUsageFlags(0), VmaAllocationCreateFlags(0), false);

    vk::AutoRelease<vk::ImageWithView> denoise_aux_albedo(gpu.vk.allocator, rt_image_create_ci, VMA_MEMORY_USAGE_AUTO,
                                                          (VmaAllocationCreateFlags)(0), false,
                                                          rt_image_view_create_ci);

    vk::AutoRelease<vk::Image> denoise_aux_albedo_readback =
        create_gpu_readback_dst_image(gpu.vk.allocator, render_target_ext, 1, 1, render_target_format,
                                      VkImageUsageFlags(0), VmaAllocationCreateFlags(0), false);

    std::vector<vk::AutoRelease<vk::FrequentUploadBuffer>> forward_renderer_uniforms;
    {
        forward_renderer_uniforms.resize(max_frames_in_flight);
        for (uint32_t i = 0; i < max_frames_in_flight; ++i) {
            forward_renderer_uniforms[i] = vk::AutoRelease<vk::FrequentUploadBuffer>(
                gpu.vk.allocator, VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                                     .size = sizeof(ForwardRendererParamsUniforms),
                                                     .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT});
        }
    }

    std::vector<vk::AutoRelease<vk::FrequentUploadBuffer>> gaussian_scene_constants;
    {
        gaussian_scene_constants.resize(max_frames_in_flight);
        for (uint32_t i = 0; i < max_frames_in_flight; ++i) {
            gaussian_scene_constants[i] = vk::AutoRelease<vk::FrequentUploadBuffer>(
                gpu.vk.allocator, VkBufferCreateInfo{.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                                                     .size = sizeof(GPUGaussianSceneConstants),
                                                     .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                                              VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT});
        }
    }

    vk::ParameterBlockMeta forward_renderer_params_block_meta;
    std::vector<vk::ParameterBlock> forward_renderer_params_block;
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
            vk::ParameterBlockMeta(gpu.vk.device, max_frames_in_flight, std::move(helper));
        forward_renderer_params_block.resize(max_frames_in_flight);
        forward_renderer_params_block_meta.allocate_blocks(max_frames_in_flight, forward_renderer_params_block);
    }

    VkPipelineLayout forward_renderer_pipeline_layout;
    VkPipeline forward_renderer_pipeline;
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
        vk::vk_check(
            vkCreatePipelineLayout(gpu.vk.device, &pipeline_layout_ci, nullptr, &forward_renderer_pipeline_layout));
        VkComputePipelineCreateInfo pipeline_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_ci.layout = forward_renderer_pipeline_layout;
        pipeline_ci.stage = forward_renderer_megakernel_prog->get_shader_stage_create_info(0);
        vk::vk_check(vkCreateComputePipelines(gpu.vk.device, VK_NULL_HANDLE, 1, &pipeline_ci, nullptr,
                                              &forward_renderer_pipeline));
    }

    uint32_t curr_frame_in_flight_index = 0;

    vk::CommandPool cp(gpu.vk.device, gpu.vk.main_queue_family_index);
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

        write_array.update_writes(gpu.vk.device);
    }

    // Each sample is its own dispatch and submit. Windows resets the GPU (TDR, reported as VK_ERROR_DEVICE_LOST) when
    // it can't preempt a dispatch for about 2 seconds, and on a large scene a dispatch of even a few samples per pixel
    // runs longer than that. spp_prog_interval only sets how often the image is read back and saved.
    for (int s_interval_start = 0; s_interval_start < spp; s_interval_start += spp_prog_interval) {
        int spp_batch = std::min(spp_prog_interval, spp - s_interval_start);
        int s_interval_end = s_interval_start + spp_batch;

        auto interval_render_start = std::chrono::steady_clock::now();
        for (int s = s_interval_start; s < s_interval_end; ++s) {
            VkCommandBuffer cb = cp.create_command_buffer();

            light_system->upload(curr_frame_in_flight_index, cb);

            gpu.vk.allocator->map(*forward_renderer_uniforms[curr_frame_in_flight_index], true, [&](std::byte *ptr) {
                ForwardRendererParamsUniforms &uniforms = *reinterpret_cast<ForwardRendererParamsUniforms *>(ptr);
                copy_camera_data_to_gpu(*camera, uniforms.camera);

                uniforms.full_render_width = (uint32_t)render_width;
                uniforms.full_render_height = (uint32_t)render_height;
                uniforms.crop_start_x = (uint32_t)crop_render_start_x;
                uniforms.crop_start_y = (uint32_t)crop_render_start_y;
                uniforms.crop_width = (uint32_t)crop_render_width;
                uniforms.crop_height = (uint32_t)crop_render_height;
                uniforms.bounces = (uint32_t)bounces;
                uniforms.spp = (uint32_t)spp;
                uniforms.spp_interval_start = (uint32_t)s;
                uniforms.spp_interval_end = (uint32_t)(s + 1);
                uniforms.rng_seed = (uint32_t)rng_seed;

                uniforms.clamp_indirect = clamp_indirect;
                uniforms.bounce_offset = bounce_offset;
                uniforms.ignore_light_occlusion = ignore_light_occlusion;
                uniforms.include_background = include_background;
                uniforms.backdrop = backdrop;
                uniforms.output_denoise_aux = output_denoise_aux;
            });

            gpu.vk.allocator->map(*gaussian_scene_constants[curr_frame_in_flight_index], true, [&](std::byte *ptr) {
                GPUGaussianSceneConstants &constants = *reinterpret_cast<GPUGaussianSceneConstants *>(ptr);
                constants = gpu_scene.get_constants();
            });

            forward_renderer_uniforms[curr_frame_in_flight_index]->upload(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            gaussian_scene_constants[curr_frame_in_flight_index]->upload(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, forward_renderer_pipeline);

            std::vector<VkDescriptorSet> desc_sets;
            desc_sets.push_back(forward_renderer_params_block[curr_frame_in_flight_index].desc_set);
            auto light_desc_sets = light_system->get_desc_set(curr_frame_in_flight_index);
            desc_sets.insert(desc_sets.end(), light_desc_sets.begin(), light_desc_sets.end());

            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, forward_renderer_pipeline_layout, 0,
                                    (uint32_t)desc_sets.size(), desc_sets.data(), 0, nullptr);
            ForwardRendererMegaKernelConstants pc;
            pc.params = forward_renderer_uniforms[curr_frame_in_flight_index]->dest.address;
            pc.scene = gaussian_scene_constants[curr_frame_in_flight_index]->dest.address;
            pc.materials = gpu_scene.material_buf->address;

            vkCmdPushConstants(cb, forward_renderer_pipeline_layout,
                               forward_renderer_megakernel_prog->entry_point_stages[0], 0,
                               sizeof(ForwardRendererMegaKernelConstants), &pc);

            // The kernel accumulates into the previous samples' result, so only the first sample may start from
            // UNDEFINED (which allows the contents to be discarded). Later samples keep the GENERAL layout
            // (readback_gpu_image also returns the images to GENERAL), but wait for the previous dispatch's writes
            // and readback copies.
            if (s == 0) {
                std::array<VkImageMemoryBarrier, 2> rt_undefined_to_general;
                rt_undefined_to_general[0] = VkImageMemoryBarrier{
                    .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                    .srcAccessMask = 0,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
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
                rt_undefined_to_general[1] = rt_undefined_to_general[0];
                rt_undefined_to_general[1].image = denoise_aux_albedo->image;
                vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VkDependencyFlags(0), {}, {}, rt_undefined_to_general);
            } else {
                const VkMemoryBarrier after_prev_sample{
                    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                    .dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                vk::pipeline_barrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VkDependencyFlags(0),
                                     std::span<const VkMemoryBarrier>(&after_prev_sample, 1), {}, {});
            }

            vk::dispatch_compute<16, 16, 1>(cb, arr3u{render_width, render_height, 1});

            if (s + 1 == s_interval_end) {
                VkImageCopy copy;
                copy.srcOffset = {0, 0, 0};
                copy.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                copy.srcSubresource.mipLevel = 0;
                copy.srcSubresource.baseArrayLayer = 0;
                copy.srcSubresource.layerCount = 1;
                copy.dstOffset = {0, 0, 0};
                copy.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                copy.dstSubresource.mipLevel = 0;
                copy.dstSubresource.baseArrayLayer = 0;
                copy.dstSubresource.layerCount = 1;
                copy.extent = render_target_ext;

                vk::readback_gpu_image(cb, render_target->image, render_target_readback->image, copy);
                vk::readback_gpu_image(cb, denoise_aux_albedo->image, denoise_aux_albedo_readback->image, copy);
            }

            cp.submit_and_wait(cb);
        }
        auto interval_render_end = std::chrono::steady_clock::now();
        get_default_logger().info("[render_gpu] [{}/{}] spp interval took {:.4f} seconds", s_interval_end, spp,
                                  std::chrono::duration<float>(interval_render_end - interval_render_start).count());

        {
            fs::path save_path = task_dir / string_format("render_gpu_spp%u.exr", s_interval_end);
            save_gpu_readback_image(save_path, *render_target_readback, render_target_format, render_target_ext,
                                    *gpu.vk.allocator, gpu.vk.device);
        }
        if (output_denoise_aux) {
            fs::path save_path = task_dir / string_format("render_gpu_spp%u_denoise_aux_albedo.exr", s_interval_end);
            save_gpu_readback_image(save_path, *denoise_aux_albedo_readback, render_target_format, render_target_ext,
                                    *gpu.vk.allocator, gpu.vk.device);
        }
    }

    // OptiX denoise the final image. The readback images currently hold the
    // final-SPP color and albedo, so a single host round-trip is all we need.
    if (output_denoise_aux) {
        OfflineDenoiser denoiser;
        if (denoiser.init(render_width, render_height, /*guide_albedo*/ true)) {
            std::vector<float> color_f4, albedo_f4, denoised_f4;
            readback_float4_image(*render_target_readback, render_target_ext, *gpu.vk.allocator, gpu.vk.device,
                                  color_f4);
            readback_float4_image(*denoise_aux_albedo_readback, render_target_ext, *gpu.vk.allocator, gpu.vk.device,
                                  albedo_f4);
            denoised_f4.resize(color_f4.size());
            if (denoiser.denoise(color_f4.data(), albedo_f4.data(), denoised_f4.data())) {
                fs::path save_path = task_dir / string_format("render_gpu_spp%u_denoised.exr", spp);
                ks::save_to_exr(reinterpret_cast<const std::byte *>(denoised_f4.data()), /*half*/ false, render_width,
                                render_height, 4, save_path);
                get_default_logger().info("[render_gpu] saved denoised image: {}", save_path.string());
            } else {
                get_default_logger().error("[render_gpu] denoise failed");
            }
        } else {
            get_default_logger().error("[render_gpu] OptiX denoiser init failed; skipping denoise.");
        }
    }

    vkDestroyPipeline(gpu.vk.device, forward_renderer_pipeline, nullptr);
    vkDestroyPipelineLayout(gpu.vk.device, forward_renderer_pipeline_layout, nullptr);

    return;
}
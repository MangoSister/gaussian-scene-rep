#pragma once
#include "gaussian.h"
#include "ks/config.h"
#include "ks/gpu/ksvk.h"
#include "ks/gpu/light.h"
#include "ks/log_util.h"
#include "ks/parallel.h"

// Simple compression by Aras-p or the I3D paper?

// Make sure the definitions, layout, alignment are consistent between cpu and gpu
// (slang is row-major)
struct GPUGaussianData
{
    float Rt[9];
    float Sinv[3];
    float mu[3];
    float normalization_factor;
    float magnitude;
    AlphaInterpType alpha_type;
};
/*
    SGGX sggx;
    float3x3 sggx_eigen_vectors; // columns
    float3 sggx_sigma2;
    PrincipleBSDFClosure closure;

    int light_index;

*/
struct GPUGaussianMaterialData
{
    float S_xx;
    float S_xy, S_yy;
    float S_xz, S_yz, S_zz;

    float sggx_eigen_vectors[9];
    ks::vec3 sggx_sigma2;

    // closure
    ks::color3 basecolor;
    float roughness;
    float ax;
    float ay;
    float metallic;
    float ior;
    float specular_r0_mul;
    float specular_trans;
    float diffuse_trans;
    float diffuse_trans_fwd;

    int light_index;
};

struct GPUGaussianSceneConstants
{
    ks::AABB3 total_bound;
    VkDeviceAddress kd_tree_storage;
    VkDeviceAddress primitives;
};

struct GPUGaussianScene
{
    // light_index_offset is added to the light_index of every emissive Gaussian, so the uploaded materials index the
    // GPU light list (see GPULightSetup). The asset itself is not modified.
    void rebuild(const GaussianSceneAsset &scene_asset, int light_index_offset = 0);

    GPUGaussianSceneConstants get_constants() const
    {
        return GPUGaussianSceneConstants{
            .total_bound = total_bound,
            .kd_tree_storage = kd_tree_storage_buf->address,
            .primitives = prim_buf->address,
        };
    }

    ks::AABB3 total_bound;
    std::vector<uint32_t> kd_tree_storage;
    std::vector<GPUGaussianData> prim_data;

    ks::vk::AutoRelease<ks::vk::Buffer> kd_tree_storage_buf;
    ks::vk::AutoRelease<ks::vk::Buffer> prim_buf;
    ks::vk::AutoRelease<ks::vk::Buffer> material_buf;
};

struct GSRLightParser : public ks::GPULightParser
{
    enum ExtendedLightFlagBits : uint32_t
    {
        Gaussian = (1 << 3),
    };

    virtual ks::LightHeader operator()(const ks::Light *light, std::vector<std::byte> &ext_buf) const
    {
        if (const GaussianLight *l = dynamic_cast<const GaussianLight *>(light); l) {
            ks::LightHeader header;
            header.flag = ExtendedLightFlagBits::Gaussian;
            header.field1 = ks::vec3::Constant(0.0f);
            header.field2 = ks::vec3::Constant(0.0f);
            header.ext = (int)ext_buf.size();

            auto append = [&](const auto &v) {
                const std::byte *b = reinterpret_cast<const std::byte *>(&v);
                ext_buf.insert(ext_buf.end(), b, b + sizeof(v));
            };
            // Same order as GSRLightParser::get_light in forward_renderer.slang. Eigen matrices are column-major
            // but the shaders read float3x3 row by row, so write the transposes.
            append(l->mu);
            append(ks::mat3(l->M.transpose()));
            append(ks::mat3(l->Minv.transpose()));
            append(ks::mat3(l->L.transpose()));
            append(ks::mat3(l->RSinv.transpose()));
            append(l->surface_area);
            append(l->Le);
            append(l->prim_id);

            return header;
        } else {
            return GPULightParser::operator()(light, ext_buf);
        }
    }
};

// The light list of the GPU renderers: sky and config lights first (GPULightSystem expects sky lights at the
// beginning), then the scene's emissive Gaussians. Pass gaussian_light_index_offset to GPUGaussianScene::rebuild.
// GPULightSystem keeps raw pointers into light_ptrs, so this must outlive it.
struct GPULightSetup
{
    std::unique_ptr<ks::EqualAreaSkyLight> sky;
    std::vector<std::unique_ptr<ks::Light>> lights;
    ks::LightPointers light_ptrs;
    int gaussian_light_index_offset = 0;
};

// Reads the optional `sky` and `light` entries of a task.
GPULightSetup build_gpu_lights(const ks::ConfigArgs &args, const GaussianSceneAsset &scene_asset);

namespace forward_renderer_params_bindings
{
constexpr uint32_t render_target = 0;
constexpr uint32_t denoise_aux_albedo = 1;
} // namespace forward_renderer_params_bindings

struct GPUPerspectiveCameraData
{
    float world_to_proj[16];
    float proj_to_camera[16];
    float camera_to_world[12];
    // Keep these parameters for convenience...
    float vfov;
    float aspect;
    float near_clip;
    float far_clip;
};

struct ForwardRendererMegaKernelConstants
{
    VkDeviceAddress params;
    VkDeviceAddress scene;
    VkDeviceAddress materials;
};

struct ForwardRendererParamsUniforms
{
    GPUPerspectiveCameraData camera;
    uint32_t bounces;
    uint32_t full_render_width;
    uint32_t full_render_height;
    uint32_t crop_start_x;
    uint32_t crop_start_y;
    uint32_t crop_width;
    uint32_t crop_height;
    uint32_t spp;
    uint32_t spp_interval_start;
    uint32_t spp_interval_end;
    uint32_t rng_seed;
    float clamp_indirect;       // 10.0
    float bounce_offset;        // 0.0, 0.01
    int ignore_light_occlusion; // false
    int include_background;     // true
    ks::vec3 backdrop;
    int output_denoise_aux; // false
};

enum TonemapMode : uint32_t
{
    Clamp,
    ACES,
    KhronosPbrNeutral,
};

struct PostKernelPushConstants
{
    TonemapMode tonemap_mode;
};

struct BuildKdTreeResult
{
    std::vector<uint32_t> kd_tree_storage;
    ks::vk::AutoRelease<ks::vk::Buffer> kd_tree_storage_buf;
    uint32_t n_nodes;
    uint32_t n_prim_refs;
};

BuildKdTreeResult build_and_upload_kd_tree(std::span<const ks::AABB3> prim_bounds, ks::AABB3 total_bound);

void save_gpu_readback_image(const fs::path &save_path, const ks::vk::Image &read_back_image, VkFormat format,
                             VkExtent3D extent, ks::vk::Allocator &allocator, VkDevice device);

inline void copy_camera_data_to_gpu(const ks::Camera &camera, GPUPerspectiveCameraData &dst)
{
    // Note: slang by default uses row-major.
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            dst.world_to_proj[4 * r + c] = camera.world_to_proj.m(r, c);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            dst.proj_to_camera[4 * r + c] = camera.proj_to_camera.m(r, c);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            dst.camera_to_world[4 * r + c] = camera.camera_to_world.m(r, c);
    dst.vfov = camera.vfov;
    dst.aspect = camera.aspect;
    dst.near_clip = camera.near_clip;
    dst.far_clip = camera.far_clip;
}
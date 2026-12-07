#include "gaussian.h"
#include "gaussian_compress.h"
#include "ks/bsdf.h"
#include "ks/camera.h"
#include "ks/file_util.h"
#include "ks/hash.h"
#include "ks/log_util.h"
#include "ks/nee.h"
#include "ks/parallel.h"
#include "ks/principled_bsdf.h"
#include "ks/rng.h"
#include "ks/sobol.h"
#include "offline_denoiser_wrapper.h"
#include "tasks.h"
#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <source_location>
#include <unordered_map>

#define TINYPLY_IMPLEMENTATION
#include <tinyply.h>

#include <nlohmann/json.hpp>

using namespace ks;

const float Gaussian::bounding_ellipsoid_scale = std::sqrt(1.0f / (-2.0f * std::log(cutoff)));

constexpr float sh_c0 = 0.28209479177387814f;

SimilarityDecomp decompose_similarity(const Transform &t)
{
    // Assume the transform is "similar" (rotation + translation + uniform scale).
    SimilarityDecomp d;
    d.scale = std::cbrt(t.m.block<3, 3>(0, 0).determinant());
    ASSERT(d.scale > 0.0f, "Similarity transform must have positive uniform scale (no mirroring).");
    d.rotate = quat(t.m.block<3, 3>(0, 0) / d.scale).normalized();
    return d;
}

void apply_similarity_to_params(const Transform &t, const SimilarityDecomp &d, vec3 &mu, quat &q, vec3 &scale)
{
    mu = t.point(mu);
    q = (d.rotate * q).normalized();
    scale *= d.scale;
}

void apply_similarity_to_sggx(const Transform &t, const SimilarityDecomp &d, SGGX &sggx)
{
    if (sggx.S_xz == 0.0f && sggx.S_yz == 0.0f && sggx.S_zz == 0.0f) {
        // Rotate delta normal.
        vec3 n(sggx.S_xx, sggx.S_xy, sggx.S_yy);
        n = t.normal(n);
        sggx.S_xx = n.x();
        sggx.S_xy = n.y();
        sggx.S_yy = n.z();
    } else {
        // Rotate SGGX: S' = R * S * R^T.
        mat3 R = d.rotate.toRotationMatrix();
        mat3 S = sggx.to_matrix();
        S = R * S * R.transpose();
        sggx = SGGX(S);
    }
}

void GaussianSceneAsset::load_from_ply(const fs::path &path, AlphaInterpType alpha_type, vec3 raw_scalar,
                                       std::optional<Transform> transform)
{
    SimilarityDecomp xform_decomp; // identity if there is no transform
    quat transform_rotate = quat::Identity();
    float transform_scale = 1.0f;
    if (transform) {
        xform_decomp = decompose_similarity(*transform);
        transform_rotate = xform_decomp.rotate;
        transform_scale = xform_decomp.scale;
    }
    auto load_start = std::chrono::steady_clock::now();

    std::vector<std::byte> byte_buffer = read_file_as_bytes(path);
    memory_stream stream((char *)byte_buffer.data(), byte_buffer.size());
    tinyply::PlyFile file;
    file.parse_header(stream);

    // Uncomment below to see all the attributes. We ignore color/SH for now.

    // std::cout << "\t[ply_header] Type: " << (file.is_binary_file() ? "binary" : "ascii") << std::endl;
    // for (const auto &c : file.get_comments())
    //     std::cout << "\t[ply_header] Comment: " << c << std::endl;
    // for (const auto &c : file.get_info())
    //     std::cout << "\t[ply_header] Info: " << c << std::endl;

    // for (const auto &e : file.get_elements()) {
    //     std::cout << "\t[ply_header] element: " << e.name << " (" << e.size << ")" << std::endl;
    //     for (const auto &p : e.properties) {
    //         std::cout << "\t[ply_header] \tproperty: " << p.name
    //                   << " (type=" << tinyply::PropertyTable[p.propertyType].str << ")";
    //         if (p.isList)
    //             std::cout << " (list_type=" << tinyply::PropertyTable[p.listType].str << ")";
    //         std::cout << std::endl;
    //     }
    // }

    bool gsr_scene = !file.get_comments().empty() && file.get_comments()[0] == "gsr_scene";
    if (gsr_scene) {
        get_default_logger().info("Load [{}] in our new GSR format.", path.string().c_str());
    } else {
        get_default_logger().info("Load [{}] in the original 3DGS format.", path.string().c_str());
    }

    if (!gsr_scene) {
        std::shared_ptr<tinyply::PlyData> data_position =
            file.request_properties_from_element("vertex", {"x", "y", "z"});
        std::shared_ptr<tinyply::PlyData> data_f_dc =
            file.request_properties_from_element("vertex", {"f_dc_0", "f_dc_1", "f_dc_2"});
        std::shared_ptr<tinyply::PlyData> data_opacity = file.request_properties_from_element("vertex", {"opacity"});
        std::shared_ptr<tinyply::PlyData> data_scale =
            file.request_properties_from_element("vertex", {"scale_0", "scale_1", "scale_2"});
        std::shared_ptr<tinyply::PlyData> data_rot =
            file.request_properties_from_element("vertex", {"rot_0", "rot_1", "rot_2", "rot_3"});
        file.read(stream);

        size_t count = data_position->count;
        const float *ptr_position = reinterpret_cast<const float *>(data_position->buffer.get_const());
        const float *ptr_f_dc = reinterpret_cast<const float *>(data_f_dc->buffer.get_const());
        const float *ptr_opacity = reinterpret_cast<const float *>(data_opacity->buffer.get_const());
        const float *ptr_scale = reinterpret_cast<const float *>(data_scale->buffer.get_const());
        const float *ptr_rot = reinterpret_cast<const float *>(data_rot->buffer.get_const());

        gaussians.resize(count);
        materials.resize(count);
        // TODO
        decomposed.position.resize(count);
        decomposed.scale.resize(count);
        decomposed.rotation.resize(count);
        decomposed.magnitude.resize(count);

        // "We use a sigmoid activation function for opacity to constrain it in
        // the [0 - 1) range and obtain smooth gradients, and an exponential
        // activation function for the scale of the covariance for similar reasons."
        parallel_for(
            count,
            [&](size_t index) {
                // PackedGaussian pg = packed[index];
                vec3 mu(ptr_position[3 * index + 0], ptr_position[3 * index + 1], ptr_position[3 * index + 2]);

                float opacity = 1.0f / (1.0f + std::exp(-ptr_opacity[index]));
                vec3 scale;
                scale.x() = std::exp(ptr_scale[3 * index + 0]);
                scale.y() = std::exp(ptr_scale[3 * index + 1]);
                scale.z() = std::exp(ptr_scale[3 * index + 2]);
                quat q;
                q.w() = ptr_rot[4 * index + 0];
                q.x() = ptr_rot[4 * index + 1];
                q.y() = ptr_rot[4 * index + 2];
                q.z() = ptr_rot[4 * index + 3];
                // Finally re-normalize the quaternions.
                q.normalize();

                if (transform) {
                    mu = transform->point(mu);
                }
                q = (transform_rotate * q).normalized();
                scale *= transform_scale;
                // scale = scale.cwiseMax(1e-3f);
                //   See 3DGS source code for this weird conversion...
                //   https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/cuda_rasterizer/forward.cu
                color3 color;
                color.x() = std::max(ptr_f_dc[3 * index + 0] * sh_c0 + 0.5f, 0.0f);
                color.y() = std::max(ptr_f_dc[3 * index + 1] * sh_c0 + 0.5f, 0.0f);
                color.z() = std::max(ptr_f_dc[3 * index + 2] * sh_c0 + 0.5f, 0.0f);

                gaussians[index] = Gaussian(mu, q, scale, opacity * raw_scalar.x(), alpha_type);

                SGGX sggx; // default value; 3DGS doesn't have this info.
                ks::PrincipledBSDF::Closure closure;
                closure.basecolor = srgb_to_linear(color);
                closure.roughness = 1.0f;
                closure.ax = 1.0f;
                closure.ay = 1.0f;
                closure.metallic = 0.0f;
                closure.ior = 1.5f;
                closure.specular_r0_mul = 0.5f;
                closure.specular_trans = 0.0f;
                closure.diffuse_trans = 0.0f;
                closure.diffuse_trans_fwd = 0.0f;
                closure.emissive = color3::Zero();
                closure.microfacet = &ggx_adapter;
                materials[index] = GaussianMaterial(sggx, closure);

                // TODO
                decomposed.position[index] = mu;
                decomposed.scale[index] = scale;
                decomposed.rotation[index] = {q.w(), q.x(), q.y(), q.z()};
                decomposed.magnitude[index] = opacity * raw_scalar.x();
            },
            size_t(256));
    } else {
        std::shared_ptr<tinyply::PlyData> data_position =
            file.request_properties_from_element("vertex", {"x", "y", "z"});
        std::shared_ptr<tinyply::PlyData> data_scale =
            file.request_properties_from_element("vertex", {"scale_0", "scale_1", "scale_2"});
        std::shared_ptr<tinyply::PlyData> data_rot =
            file.request_properties_from_element("vertex", {"rot_0", "rot_1", "rot_2", "rot_3"});
        std::shared_ptr<tinyply::PlyData> data_intensity_scale =
            file.request_properties_from_element("vertex", {"intensity_scale"});

        std::shared_ptr<tinyply::PlyData> data_sggx = file.request_properties_from_element(
            "vertex", {"sggx_xx", "sggx_xy", "sggx_yy", "sggx_xz", "sggx_yz", "sggx_zz"});
        std::shared_ptr<tinyply::PlyData> data_basecolor =
            file.request_properties_from_element("vertex", {"basecolor_r", "basecolor_g", "basecolor_b"});
        std::shared_ptr<tinyply::PlyData> data_ax = file.request_properties_from_element("vertex", {"ax"});
        std::shared_ptr<tinyply::PlyData> data_ay = file.request_properties_from_element("vertex", {"ay"});
        std::shared_ptr<tinyply::PlyData> data_metallic = file.request_properties_from_element("vertex", {"metallic"});
        std::shared_ptr<tinyply::PlyData> data_ior = file.request_properties_from_element("vertex", {"ior"});
        std::shared_ptr<tinyply::PlyData> data_specular_r0_mul =
            file.request_properties_from_element("vertex", {"specular_r0_mul"});
        std::shared_ptr<tinyply::PlyData> data_specular_trans =
            file.request_properties_from_element("vertex", {"specular_trans"});
        std::shared_ptr<tinyply::PlyData> data_emissive =
            file.request_properties_from_element("vertex", {"emissive_r", "emissive_g", "emissive_b"});

        file.read(stream);

        size_t count = data_position->count;
        const float *ptr_position = reinterpret_cast<const float *>(data_position->buffer.get_const());
        const float *ptr_scale = reinterpret_cast<const float *>(data_scale->buffer.get_const());
        const float *ptr_rot = reinterpret_cast<const float *>(data_rot->buffer.get_const());
        const float *ptr_intensity_scale = reinterpret_cast<const float *>(data_intensity_scale->buffer.get_const());

        const float *ptr_sggx = reinterpret_cast<const float *>(data_sggx->buffer.get_const());
        const color3 *ptr_basecolor = reinterpret_cast<const color3 *>(data_basecolor->buffer.get_const());
        const float *ptr_ax = reinterpret_cast<const float *>(data_ax->buffer.get_const());
        const float *ptr_ay = reinterpret_cast<const float *>(data_ay->buffer.get_const());
        const float *ptr_metallic = reinterpret_cast<const float *>(data_metallic->buffer.get_const());
        const float *ptr_ior = reinterpret_cast<const float *>(data_ior->buffer.get_const());
        const float *ptr_specular_r0_mul = reinterpret_cast<const float *>(data_specular_r0_mul->buffer.get_const());
        const float *ptr_specular_trans = reinterpret_cast<const float *>(data_specular_trans->buffer.get_const());
        const color3 *ptr_emissive = reinterpret_cast<const color3 *>(data_emissive->buffer.get_const());

        gaussians.resize(count);
        materials.resize(count);
        // TODO
        decomposed.position.resize(count);
        decomposed.scale.resize(count);
        decomposed.rotation.resize(count);
        decomposed.magnitude.resize(count);

        Combinable<std::vector<GaussianLight>> lights_cb;

        parallel_for(
            count,
            [&](size_t index) {
                vec3 mu(ptr_position[3 * index + 0], ptr_position[3 * index + 1], ptr_position[3 * index + 2]);

                vec3 scale;
                scale.x() = ptr_scale[3 * index + 0];
                scale.y() = ptr_scale[3 * index + 1];
                scale.z() = ptr_scale[3 * index + 2];
                quat q;
                q.w() = ptr_rot[4 * index + 0];
                q.x() = ptr_rot[4 * index + 1];
                q.y() = ptr_rot[4 * index + 2];
                q.z() = ptr_rot[4 * index + 3];
                // Finally re-normalize the quaternions.
                q.normalize();

                if (transform) {
                    mu = transform->point(mu);
                }
                q = (transform_rotate * q).normalized();
                scale *= transform_scale;
                // scale = scale.cwiseMax(1e-3f);
                gaussians[index] = Gaussian(mu, q, scale, ptr_intensity_scale[index], alpha_type);

                SGGX sggx;
                ks::PrincipledBSDF::Closure closure;

                sggx.S_xx = ptr_sggx[6 * index + 0];
                sggx.S_xy = ptr_sggx[6 * index + 1];
                sggx.S_yy = ptr_sggx[6 * index + 2];
                sggx.S_xz = ptr_sggx[6 * index + 3];
                sggx.S_yz = ptr_sggx[6 * index + 4];
                sggx.S_zz = ptr_sggx[6 * index + 5];

                if (transform) {
                    apply_similarity_to_sggx(*transform, xform_decomp, sggx);
                }

                closure.basecolor = ptr_basecolor[index];
                closure.ax = ptr_ax[index];
                closure.ay = ptr_ay[index];
                // TODO.
                closure.roughness = std::sqrt(0.5f * (closure.ax + closure.ay));
                closure.metallic = ptr_metallic[index];
                closure.ior = ptr_ior[index];
                // F0 multiplier, 1.0 neutral (= 2 * Blender's Specular IOR Level).
                closure.specular_r0_mul = ptr_specular_r0_mul[index];
                closure.specular_trans = ptr_specular_trans[index];
                closure.diffuse_trans = 0.0f;
                closure.diffuse_trans_fwd = 0.0f;
                closure.emissive.x() = ptr_emissive[index].x() * raw_scalar.x();
                closure.emissive.y() = ptr_emissive[index].y() * raw_scalar.y();
                closure.emissive.z() = ptr_emissive[index].z() * raw_scalar.z();
                closure.microfacet = &ggx_adapter;

                materials[index] = GaussianMaterial(sggx, closure);

                if (!closure.emissive.cwiseMax(0.0f).isZero()) {
                    lights_cb.local().emplace_back(mu, q, scale, closure.emissive, (uint32_t)index);
                    // For now set emissive as fully opaque
                    gaussians[index].intensity_scale = 10000.0f;
                }

                // TODO
                decomposed.position[index] = mu;
                decomposed.scale[index] = scale;
                decomposed.rotation[index] = {q.w(), q.x(), q.y(), q.z()};
                decomposed.magnitude[index] = ptr_intensity_scale[index];
            },
            size_t(256));

        lights_cb.combine_each(
            [&](const std::vector<GaussianLight> &local) { lights.insert(lights.end(), local.begin(), local.end()); });
        // The per-thread order depends on scheduling. Sort so the light list (and light sampling) is reproducible.
        std::sort(lights.begin(), lights.end(),
                  [](const GaussianLight &a, const GaussianLight &b) { return a.prim_id < b.prim_id; });
        lights.shrink_to_fit();
        for (int light_idx = 0; light_idx < (int)lights.size(); ++light_idx) {
            materials[lights[light_idx].prim_id].light_index = light_idx;
        }
    }

    // DEBUG
    // vec3 pos(0.0f, 0.0f, 1.5f);
    // quat q = quat::Identity();
    // vec3 scale(0.1f, 0.01f, 0.01f);
    // decomposed.position.push_back(pos);
    // decomposed.rotation.push_back({1, 0, 0, 0});
    // decomposed.scale.push_back(scale);
    // decomposed.magnitude.push_back(inf);
    // gaussians.push_back(Gaussian(pos, q, scale, 10000.0f, AlphaInterpType::Raw));
    // SGGX sggx;
    // PrincipledBSDF::Closure closure;
    // closure.basecolor = color3::Zero();
    // closure.ax = 1.0f;
    // closure.ay = 1.0f;
    // closure.metallic = 0.0f;
    // closure.ior = 1.5f;
    // closure.specular_r0_mul = 0.0f;
    // closure.specular_trans = 0.0f;
    // closure.emissive = color3(5, 5, 5);
    // closure.microfacet = &ggx_adapter;
    // materials.push_back(GaussianMaterial(sggx, closure));
    // materials.back().light_index = 0;
    // lights.push_back(GaussianLight(pos, q, scale, closure.emissive, gaussians.size() - 1));
    //

    auto load_end = std::chrono::steady_clock::now();
    get_default_logger().info("[load_from_ply]: {} took {:.1f} seconds", path.string().c_str(),
                              std::chrono::duration<float>(load_end - load_start).count());
}

std::unique_ptr<GaussianSceneAsset> create_random_scene(const RandomSceneArgs &args)
{
    std::vector<Gaussian> gaussians(args.n_gaussians);
    std::vector<GaussianMaterial> materials(args.n_gaussians);

    std::vector<vec3> decomp_position(args.n_gaussians);
    std::vector<vec3> decomp_scale(args.n_gaussians);
    std::vector<std::array<float, 4>> decomp_rotation(args.n_gaussians);
    std::vector<float> decomp_magnitude(args.n_gaussians);

    RNG rng(args.rng_seed);
    vec3 ext = args.bound.extents();
    for (uint32_t i = 0; i < args.n_gaussians; ++i) {
        vec3 mu = args.bound.lerp(rng.next3d());
        vec3 scale = lerp(vec3::Constant(0.001f).array(), vec3::Constant(0.05f).array(), rng.next3d().array());
        scale = scale.cwiseProduct(ext);
        quat rotation = sample_uniform_rotation(rng.next(), rng.next(), rng.next());
        float intensity_scale = std::lerp(0.05f, 1.0f, rng.next()) * args.global_intensity_scale;
        gaussians[i] = Gaussian(mu, rotation, scale, intensity_scale, AlphaInterpType::Raw);

        decomp_position[i] = mu;
        decomp_scale[i] = scale;
        decomp_rotation[i] = {rotation.w(), rotation.x(), rotation.y(), rotation.z()};
        decomp_magnitude[i] = intensity_scale;

        SGGX sggx(args.sggx_w, args.sggx_sigma, args.sggx_surface);
        PrincipledBSDF::Closure closure;
        closure.basecolor = rng.next3d();
        closure.ax = args.mat_alpha;
        closure.ay = args.mat_alpha;
        closure.metallic = args.mat_metallic;
        closure.ior = 1.5f;
        closure.specular_r0_mul = 0.5f;
        closure.specular_trans = 0.0f;
        closure.emissive = color3::Zero();
        closure.microfacet = &ggx_adapter;
        materials[i] = GaussianMaterial(sggx, closure);
        if (args.sggx_sigma < 0.01f) {
            materials[i].set_delta_ndf(args.sggx_w);
        }
    }
    std::unique_ptr<GaussianSceneAsset> scene_asset = std::make_unique<GaussianSceneAsset>();
    scene_asset->gaussians = std::move(gaussians);
    scene_asset->materials = std::move(materials);
    scene_asset->decomposed.position = std::move(decomp_position);
    scene_asset->decomposed.scale = std::move(decomp_scale);
    scene_asset->decomposed.rotation = std::move(decomp_rotation);
    scene_asset->decomposed.magnitude = std::move(decomp_magnitude);
    return scene_asset;
}

PrincipledBSDF::Closure load_principle_bsdf_closure(const ks::ConfigArgs &args)
{
    PrincipledBSDF::Closure closure;
    closure.basecolor = args.load_vec3("basecolor").array();
    closure.roughness = args.load_float("roughness");
    closure.ax = closure.ay = sqr(closure.roughness);
    closure.metallic = args.load_float("metallic");
    closure.ior = args.load_float("ior");
    closure.specular_r0_mul = args.load_float("specular_r0_mul");
    closure.specular_trans = 0.0f;
    closure.emissive = args.load_vec3("emissive").array();
    closure.diffuse_trans = 0.0f;
    closure.diffuse_trans_fwd = 0.0f;
    closure.microfacet = &ggx_adapter;
    return closure;
}

std::unique_ptr<GaussianSceneAsset> create_ellipsoid_scene(const ks::ConfigArgs &args)
{
    std::unique_ptr<GaussianSceneAsset> scene = std::make_unique<GaussianSceneAsset>();

    scene->gaussians.resize(1);
    scene->materials.resize(1);
    scene->decomposed.position.resize(1);
    scene->decomposed.rotation.resize(1);
    scene->decomposed.scale.resize(1);
    scene->decomposed.magnitude.resize(1);

    vec3 mu = args.load_vec3("position");
    vec4 quat_vec = args.load_vec4("rotation");
    quat q;
    q.w() = quat_vec[0];
    q.x() = quat_vec[1];
    q.y() = quat_vec[2];
    q.z() = quat_vec[3];
    q.normalize();
    vec3 scale = args.load_vec3("scale");
    scale *= Gaussian::bounding_ellipsoid_scale;

    float magnitude = args.load_float("magnitude");
    scene->gaussians[0] = Gaussian(mu, q, scale, magnitude, AlphaInterpType::Raw);
    scene->decomposed.position[0] = mu;
    scene->decomposed.rotation[0] = {q.w(), q.x(), q.y(), q.z()};
    scene->decomposed.scale[0] = scale;
    scene->decomposed.magnitude[0] = magnitude;

    float sigma = args.load_float("sigma");
    vec3 n = args.load_vec3("normal", true);
    SGGX sggx;
    if (sigma == 0.0f) {
        sggx.S_xx = n.x();
        sggx.S_xy = n.y();
        sggx.S_yy = n.z();
        sggx.S_xz = sggx.S_yz = sggx.S_zz = 0.0f;
    } else {
        sggx = SGGX(n, sigma, true);
    }
    PrincipledBSDF::Closure closure = load_principle_bsdf_closure(args);
    scene->materials[0] = GaussianMaterial(sggx, closure);
    if (!closure.emissive.cwiseMax(0.0f).isZero()) {
        scene->lights.emplace_back(mu, q, scale, closure.emissive, 0);
        scene->materials[0].light_index = 0;
        // For now set emissive as fully opaque
        scene->gaussians[0].intensity_scale = 10000.0f;
    }

    return scene;
}

std::unique_ptr<GaussianSceneAsset> create_cylinder_scene(const ks::ConfigArgs &args)
{
    std::unique_ptr<GaussianSceneAsset> scene = std::make_unique<GaussianSceneAsset>();

    float length = args.load_float("length");
    float radius = args.load_float("radius");
    int n_segments = args.load_integer("n_segments");
    float magnitude = args.load_float("magnitude");

    float sigma = args.load_float("sigma");
    vec3 tangent = args.load_vec3("tangent", true);
    SGGX sggx(tangent, sigma, false);
    PrincipledBSDF::Closure closure = load_principle_bsdf_closure(args);

    scene->gaussians.resize(n_segments);
    scene->materials.resize(n_segments);
    scene->decomposed.position.resize(n_segments);
    scene->decomposed.rotation.resize(n_segments);
    scene->decomposed.scale.resize(n_segments);
    scene->decomposed.magnitude.resize(n_segments);

    for (int i = 0; i < n_segments; ++i) {
        vec3 mu =
            lerp(vec3(0.0f, 0.0f, -0.5f * length), vec3(0.0f, 0.0f, 0.5f * length), (i + 0.5f) / (float)n_segments);
        vec3 scale(radius, radius, length / n_segments);
        scale *= Gaussian::bounding_ellipsoid_scale;
        scene->gaussians[i] = Gaussian(mu, quat::Identity(), scale, magnitude, AlphaInterpType::Raw);
        scene->decomposed.position[i] = mu;
        scene->decomposed.rotation[i] = {1.0f, 0.0f, 0.0f, 0.0f};
        scene->decomposed.scale[i] = scale;
        scene->decomposed.magnitude[i] = magnitude;

        scene->materials[i] = GaussianMaterial(sggx, closure);
    }

    return scene;
}

std::unique_ptr<GaussianSceneAsset> create_gaussian_scene_asset(const ks::ConfigArgs &args)
{
    std::unique_ptr<GaussianSceneAsset> scene = std::make_unique<GaussianSceneAsset>();
    auto models = args["models"];
    // Dedup compressed stores: the same .gsrc referenced N times is read once.
    std::unordered_map<std::string, std::shared_ptr<CompressedGaussianStore>> gsrc_store_cache;
    for (uint32_t i = 0; i < models.array_size(); ++i) {
        auto m = models[i];

        std::unique_ptr<GaussianSceneAsset> model;
        std::string builtin = m.load_string("builtin", std::string());
        if (builtin == "random") {
            RandomSceneArgs random_scene_args;
            random_scene_args.n_gaussians = m.load_integer("n_gaussians");
            random_scene_args.bound.min = m.load_vec3("bound_min");
            random_scene_args.bound.max = m.load_vec3("bound_max");
            random_scene_args.global_intensity_scale = m.load_float("global_intensity_scale");
            random_scene_args.sggx_w = m.load_vec3("sggx_w", true, vec3(0.0f, 0.0f, 1.0f));
            random_scene_args.sggx_sigma = m.load_float("sggx_sigma", 1.0f);
            random_scene_args.sggx_surface = m.load_bool("sggx_surface", true);
            random_scene_args.mat_alpha = m.load_float("mat_alpha", 1.0f);
            random_scene_args.mat_metallic = m.load_float("mat_metallic", 0.0f);
            random_scene_args.rng_seed = m.load_integer("rng_seed");
            model = create_random_scene(random_scene_args);
            get_default_logger().info("Model [built in random] has {} gaussians and {} emissives.",
                                      (uint32_t)model->gaussians.size(), (uint32_t)model->lights.size());
        } else if (builtin == "ellipsoid") {
            model = create_ellipsoid_scene(m);
            get_default_logger().info("Model [built in ellipsoid] has {} gaussians and {} emissives.",
                                      (uint32_t)model->gaussians.size(), (uint32_t)model->lights.size());
        } else if (builtin == "cylinder") {
            model = create_cylinder_scene(m);
            get_default_logger().info("Model [built in cylinder] has {} gaussians and {} emissives.",
                                      (uint32_t)model->gaussians.size(), (uint32_t)model->lights.size());
        } else {
            fs::path path = m.load_path("path");
            if (!fs::exists(path)) {
                get_default_logger().critical("[gaussian_scene] Model file not found: {}", path.string());
                std::exit(EXIT_FAILURE);
            }

            // Compressed (.gsrc) model: load as a compressed segment and skip the
            // uncompressed merge below. The backing store is deduped by canonical
            // path (read from disk once); each entry carries its own transform.
            if (path.extension() == ".gsrc") {
                std::string key = fs::weakly_canonical(path).string();
                auto cached = gsrc_store_cache.find(key);
                CompressedSegment seg;
                if (cached != gsrc_store_cache.end()) {
                    seg.store = cached->second;
                } else {
                    seg.store = std::make_shared<CompressedGaussianStore>(CompressedGaussianStore::read(path));
                    gsrc_store_cache.emplace(key, seg.store);
                }
                if (m.contains("transform")) {
                    seg.transform = m.load_transform("transform");
                    seg.xform_decomp = decompose_similarity(*seg.transform);
                }
                get_default_logger().info("Model [{}] is compressed and has {} gaussians.", path.string().c_str(),
                                          (uint32_t)seg.store->size());
                scene->compressed_segments.push_back(std::move(seg));
                continue;
            }

            vec3 raw_scalar = m.load_vec3("scalar", false, vec3(1.0f, 1.0f, 1.0f));

            std::string alpha_type_name = m.load_string("alpha_type", "");
            AlphaInterpType alpha_type;
            if (alpha_type_name == "raw") {
                alpha_type = AlphaInterpType::Raw;
            } else if (alpha_type_name == "scale") {
                alpha_type = AlphaInterpType::Scale;
            } else {
                get_default_logger().critical("[gaussian_scene] Model {} needs alpha_type = \"raw\" or \"scale\"{}.",
                                              path.string(),
                                              alpha_type_name.empty() ? "" : " (got \"" + alpha_type_name + "\")");
                std::exit(EXIT_FAILURE);
            }

            std::optional<Transform> t;
            if (m.contains("transform")) {
                t = m.load_transform("transform");
            }
            model = std::make_unique<GaussianSceneAsset>();
            model->load_from_ply(path, alpha_type, raw_scalar, t);
            get_default_logger().info("Model [{}] has {} gaussians and {} emissives.", path.string().c_str(),
                                      (uint32_t)model->gaussians.size(), (uint32_t)model->lights.size());
        }

        // Merge the uncompressed `model` into the flat pool. Compressed models
        // (handled above via `continue`) never reach here.
        uint32_t old_n_gaussians = (uint32_t)scene->gaussians.size();
        for (auto &l : model->lights) {
            model->materials[l.prim_id].light_index += (int)scene->lights.size();
            l.prim_id += old_n_gaussians;
        }
        scene->lights.insert(scene->lights.end(), model->lights.begin(), model->lights.end());

        uint32_t new_n_gaussians = old_n_gaussians + (uint32_t)model->gaussians.size();
        scene->decomposed.position.resize(new_n_gaussians);
        scene->decomposed.rotation.resize(new_n_gaussians);
        scene->decomposed.scale.resize(new_n_gaussians);
        scene->gaussians.resize(new_n_gaussians);
        scene->materials.resize(new_n_gaussians);
        parallel_for(new_n_gaussians - old_n_gaussians, [&](uint32_t offset) {
            scene->decomposed.position[old_n_gaussians + offset] = std::move(model->decomposed.position[offset]);
            scene->decomposed.rotation[old_n_gaussians + offset] = std::move(model->decomposed.rotation[offset]);
            scene->decomposed.scale[old_n_gaussians + offset] = std::move(model->decomposed.scale[offset]);
            scene->gaussians[old_n_gaussians + offset] = std::move(model->gaussians[offset]);
            scene->materials[old_n_gaussians + offset] = std::move(model->materials[offset]);
        });
    }

    // Place the compressed segments after the uncompressed pool in the global
    // index space, and aggregate their emissive Gaussians into the global light
    // list (each emissive Gaussian becomes one GaussianLight).
    uint32_t global_offset = (uint32_t)scene->gaussians.size();
    for (CompressedSegment &seg : scene->compressed_segments) {
        seg.global_offset = global_offset;
        seg.light_base = (uint32_t)scene->lights.size();
        for (uint32_t local : seg.store->emissive_indices) {
            vec3 pos, scale;
            quat rot;
            float intensity;
            AlphaInterpType at;
            bool emissive;
            seg.store->decode_raw(local, pos, rot, scale, intensity, at, emissive);
            if (seg.transform)
                apply_similarity_to_params(*seg.transform, seg.xform_decomp, pos, rot, scale);
            color3 Le = seg.store->decode_material(local).closure.emissive;
            scene->lights.emplace_back(pos, rot, scale, Le, seg.global_offset + local);
        }
        global_offset += seg.store->size();
    }

    uint32_t n_uncompressed = (uint32_t)scene->gaussians.size();
    get_default_logger().info("Scene has total {} gaussians ({} uncompressed + {} compressed) and {} emissives.",
                              scene->num_gaussians(), n_uncompressed, scene->num_gaussians() - n_uncompressed,
                              (uint32_t)scene->lights.size());
    return scene;
}

void export_scene_asset(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    GaussianSceneAsset *scene_asset =
        const_cast<GaussianSceneAsset *>(args.asset_table().get<GaussianSceneAsset>(args.load_string("scene")));
    std::string output_name = args.load_string("output_name", "exported.ply");
    scene_asset->save_to_ply(task_dir / output_name);
}

void GaussianSceneAsset::save_to_ply(const fs::path &path)
{
    // Build full per-Gaussian arrays over the unified index space. For the
    // uncompressed pool this reads `decomposed`/`materials` directly; for
    // compressed segments it decodes on the fly.
    uint32_t N = num_gaussians();

    std::vector<ks::vec3> position(N);
    std::vector<ks::vec3> scale(N);
    std::vector<std::array<float, 4>> rotation(N);
    std::vector<float> intensity_scale(N);
    std::vector<std::array<float, 6>> sggx(N);
    std::vector<ks::color3> basecolor(N);
    std::vector<float> ax(N);
    std::vector<float> ay(N);
    std::vector<float> metallic(N);
    std::vector<float> ior(N);
    std::vector<float> specular_r0_mul(N);
    std::vector<float> specular_trans(N);
    std::vector<ks::color3> emissive(N);
    parallel_for(N, [&](uint32_t index) {
        if (index < gaussians.size()) {
            ASSERT(!decomposed.position.empty(), "save_to_ply: missing decomposed parameters.");
            position[index] = decomposed.position[index];
            scale[index] = decomposed.scale[index];
            rotation[index] = decomposed.rotation[index];
            intensity_scale[index] = gaussians[index].intensity_scale;
        } else {
            for (const auto &seg : compressed_segments) {
                if (index < seg.global_offset + seg.store->size()) {
                    quat q;
                    AlphaInterpType at;
                    bool em;
                    seg.store->decode_raw(index - seg.global_offset, position[index], q, scale[index],
                                          intensity_scale[index], at, em);
                    if (seg.transform)
                        apply_similarity_to_params(*seg.transform, seg.xform_decomp, position[index], q,
                                                   scale[index]);
                    rotation[index] = {q.w(), q.x(), q.y(), q.z()};
                    break;
                }
            }
        }

        GaussianMaterial mat = decode_material(index);
        sggx[index][0] = mat.sggx.S_xx;
        sggx[index][1] = mat.sggx.S_xy;
        sggx[index][2] = mat.sggx.S_yy;
        sggx[index][3] = mat.sggx.S_xz;
        sggx[index][4] = mat.sggx.S_yz;
        sggx[index][5] = mat.sggx.S_zz;
        basecolor[index] = mat.closure.basecolor;
        ax[index] = mat.closure.ax;
        ay[index] = mat.closure.ay;
        metallic[index] = mat.closure.metallic;
        ior[index] = mat.closure.ior;
        specular_r0_mul[index] = mat.closure.specular_r0_mul;
        specular_trans[index] = mat.closure.specular_trans;
        emissive[index] = mat.closure.emissive;
    });

    std::fstream stream(path, std::ios::out | std::ios::binary);
    if (stream.fail()) {
        fprintf(stderr, "[save_to_ply]: Failed to create file [%s].\n", path.string().c_str());
        std::abort();
    }

    tinyply::PlyFile file;

    file.get_comments().push_back("gsr_scene");

    file.add_properties_to_element("vertex", {"x", "y", "z"}, tinyply::Type::FLOAT32, position.size(),
                                   reinterpret_cast<uint8_t *>(position.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"scale_0", "scale_1", "scale_2"}, tinyply::Type::FLOAT32, scale.size(),
                                   reinterpret_cast<uint8_t *>(scale.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"rot_0", "rot_1", "rot_2", "rot_3"}, tinyply::Type::FLOAT32,
                                   rotation.size(), reinterpret_cast<uint8_t *>(rotation.data()),
                                   tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"intensity_scale"}, tinyply::Type::FLOAT32, intensity_scale.size(),
                                   reinterpret_cast<uint8_t *>(intensity_scale.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"sggx_xx", "sggx_xy", "sggx_yy", "sggx_xz", "sggx_yz", "sggx_zz"},
                                   tinyply::Type::FLOAT32, sggx.size(), reinterpret_cast<uint8_t *>(sggx.data()),
                                   tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"basecolor_r", "basecolor_g", "basecolor_b"}, tinyply::Type::FLOAT32,
                                   basecolor.size(), reinterpret_cast<uint8_t *>(basecolor.data()),
                                   tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"ax"}, tinyply::Type::FLOAT32, ax.size(),
                                   reinterpret_cast<uint8_t *>(ax.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"ay"}, tinyply::Type::FLOAT32, ay.size(),
                                   reinterpret_cast<uint8_t *>(ay.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"metallic"}, tinyply::Type::FLOAT32, metallic.size(),
                                   reinterpret_cast<uint8_t *>(metallic.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"ior"}, tinyply::Type::FLOAT32, ior.size(),
                                   reinterpret_cast<uint8_t *>(ior.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"specular_r0_mul"}, tinyply::Type::FLOAT32, specular_r0_mul.size(),
                                   reinterpret_cast<uint8_t *>(specular_r0_mul.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"specular_trans"}, tinyply::Type::FLOAT32, specular_trans.size(),
                                   reinterpret_cast<uint8_t *>(specular_trans.data()), tinyply::Type::INVALID, 0);

    file.add_properties_to_element("vertex", {"emissive_r", "emissive_g", "emissive_b"}, tinyply::Type::FLOAT32,
                                   emissive.size(), reinterpret_cast<uint8_t *>(emissive.data()),
                                   tinyply::Type::INVALID, 0);

    file.write(stream, true);
}

//-----------------------------------------------------------------------------
// [CPU kd-tree based acceleration structure for gaussian scene]
//-----------------------------------------------------------------------------

enum class EdgeType
{
    Start,
    End
};

struct BoundEdge
{
    BoundEdge() = default;

    BoundEdge(float t, int prim_num, bool starting) : t(t), prim_num(prim_num)
    {
        type = starting ? EdgeType::Start : EdgeType::End;
    }

    float t;
    int prim_num;
    EdgeType type;
};

// ---------------------------------------------------------------------------
// Per-thread decode cache (the per-traversal memo).
//
// decode_gaussian(asset, prim_id) is a pure function, so a decoded Gaussian stays
// valid for the whole lifetime of a kd-tree. A small direct-mapped, per-thread
// cache collapses the redundant re-decodes of the same Gaussian across the many
// kd-tree leaves its AABB straddles (measured: 70.9% of all leaf visits on the
// LoD-fan). Each kd-tree instance gets a unique cache_gen, so a stale entry —
// including one from a reused asset address — can never false-hit. Instanced
// .gsrc segments do not break purity: every global prim_id maps to exactly one
// segment + transform, so caching the post-transform Gaussian is correct.
//
// Net win is content-dependent: on the compressed path the saved on-the-fly
// decode pays for the cache check (1.79x measured at fan scale); on the
// uncompressed path the slot write contends with thread-local data and the
// raw gaussians[id] load is already fast, so the memo regresses ~13%. Default
// is therefore gated on asset->has_compressed(); TOML can override via
// `accel.use_memo` for benchmarking.
// ---------------------------------------------------------------------------
namespace
{
std::atomic<uint32_t> g_kdtree_cache_gen{0};

uint32_t next_kdtree_cache_gen() { return g_kdtree_cache_gen.fetch_add(1, std::memory_order_relaxed) + 1; }

struct DecodeCache
{
    static constexpr uint32_t count = 256; // power of two; ~28 distinct prims per traversal
    static constexpr uint32_t mask = count - 1;
    struct Slot
    {
        uint32_t gen = 0;                  // 0 => empty; never equals a real cache_gen (>= 1)
        uint32_t prim_id = uint32_t(-1);
        Gaussian gaussian;
    };
    Slot slots[count];
};
thread_local DecodeCache t_decode_cache;
} // namespace

Gaussian GaussianKdTreeAccel::prim(int i) const
{
    uint32_t id = (uint32_t)i;
    if (!use_memo)
        return asset->decode_gaussian(id);
    DecodeCache::Slot &slot = t_decode_cache.slots[id & DecodeCache::mask];
    if (slot.gen == cache_gen && slot.prim_id == id) {
        decode_stats_cache_hit();
        return slot.gaussian;
    }
    decode_stats_cache_miss();
    slot.gaussian = asset->decode_gaussian(id);
    slot.gen = cache_gen;
    slot.prim_id = id;
    return slot.gaussian;
}

GaussianKdTreeAccel::GaussianKdTreeAccel(const GaussianSceneAsset &scene_asset, int isect_cost, int traversal_cost,
                                         float empty_bonus, int max_prims, int max_depth, bool use_memo,
                                         bool aabb_prefilter)
    : isect_cost(isect_cost), traversal_cost(traversal_cost), max_prims(max_prims), empty_bonus(empty_bonus),
      asset(&scene_asset)
{
    cache_gen = next_kdtree_cache_gen();
    this->use_memo = use_memo;
    this->aabb_prefilter = aabb_prefilter;
    // Build kd-tree aggregate
    next_free_node = n_alloced_nodes = 0;
    size_t n_prims = scene_asset.num_gaussians();
    if (max_depth <= 0)
        max_depth = std::round(8 + 1.3f * log2_int(int64_t(n_prims)));
    // Compute bounds for kd-tree construction. Decoding compressed segments here
    // is a one-time cost at build. Stored as a member (prim_bounds) and reused as the
    // resident AABB table for the cheap per-leaf-prim pre-filter at traversal time.
    prim_bounds.resize(n_prims);
    parallel_for((uint32_t)n_prims, [&](uint32_t i) { prim_bounds[i] = scene_asset.gaussian_bound(i); });
    for (const AABB3 &b : prim_bounds)
        total_bound = join(total_bound, b);

    // Allocate working memory for kd-tree construction
    std::vector<BoundEdge> edges[3];
    for (int i = 0; i < 3; ++i)
        edges[i].resize(2 * n_prims);

    std::vector<int> prims0(n_prims);
    std::vector<int> prims1((size_t)(max_depth + 1) * n_prims);

    // Initialize _primNums_ for kd-tree construction
    std::vector<int> prim_nums(n_prims);
    for (size_t i = 0; i < n_prims; ++i)
        prim_nums[i] = (int)i;

    // Start recursive construction of kd-tree
    build_recursive(0, total_bound, prim_bounds, prim_nums, max_depth, edges, std::span<int>(prims0),
                    std::span<int>(prims1), 0);

    // If the AABB pre-filter is disabled, prim_bounds is only used at build time --
    // release the ~24 B/Gaussian after the build. Otherwise keep resident for the leaf loop.
    if (!aabb_prefilter) {
        std::vector<AABB3>().swap(prim_bounds);
    }

    // cdf_majorants = std::make_unique<CdfMajorant[]>(next_free_node);
    // build_cdf_majorant_recursive(0, -1, total_bound);
    // build_cdf_majorant();
}

void GaussianKdTreeAccel::build_recursive(int node_num, const AABB3 &node_bound,
                                          const std::vector<AABB3> &all_prim_bounds, std::span<const int> prim_nums,
                                          int depth, std::vector<BoundEdge> edges[3], std::span<int> prims0,
                                          std::span<int> prims1, int bad_refines)
{
    ASSERT(node_num == next_free_node);
    // Get next free node from _nodes_ array
    if (next_free_node == n_alloced_nodes) {
        int n_new_alloc_nodes = std::max(2 * n_alloced_nodes, 512);
        auto n = std::make_unique<KdTreeNode[]>(n_new_alloc_nodes);
        if (n_alloced_nodes > 0) {
            std::memcpy(n.get(), nodes.get(), n_alloced_nodes * sizeof(KdTreeNode));
        }
        std::swap(nodes, n);
        n = nullptr;
        n_alloced_nodes = n_new_alloc_nodes;
    }
    ++next_free_node;

    // Initialize leaf node if termination criteria met
    if (prim_nums.size() <= max_prims || depth == 0) {
        nodes[node_num].init_leaf(prim_nums, &primitive_indices);
        return;
    }

    // Initialize interior node and continue recursion
    // Choose split axis position for interior node
    int best_axis = -1, best_offset = -1;
    float best_cost = inf, leaf_cost = isect_cost * prim_nums.size();
    float inv_total_sa = 1 / node_bound.surfaceArea();
    // Choose which axis to split along
    int axis = node_bound.largestAxis();

    // Choose split along axis and attempt to partition primitives
    int retries = 0;
    size_t n_primitives = prim_nums.size();
retrySplit:
    // Initialize edges for _axis_
    for (size_t i = 0; i < n_primitives; ++i) {
        int pn = prim_nums[i];
        const AABB3 &b = all_prim_bounds[pn];
        edges[axis][2 * i] = BoundEdge(b.min[axis], pn, true);
        edges[axis][2 * i + 1] = BoundEdge(b.max[axis], pn, false);
    }
    // Sort _edges_ for _axis_
    std::sort(edges[axis].begin(), edges[axis].begin() + 2 * n_primitives,
              [](const BoundEdge &e0, const BoundEdge &e1) -> bool {
                  return std::tie(e0.t, e0.type) < std::tie(e1.t, e1.type);
              });

    // Compute cost of all splits for _axis_ to find best
    int n_below = 0, n_above = prim_nums.size();
    for (size_t i = 0; i < 2 * prim_nums.size(); ++i) {
        if (edges[axis][i].type == EdgeType::End)
            --n_above;
        float edge_t = edges[axis][i].t;
        if (edge_t > node_bound.min[axis] && edge_t < node_bound.max[axis]) {
            // Compute child surface areas for split at _edgeT_
            vec3 d = node_bound.max - node_bound.min;
            int other_axis_0 = (axis + 1) % 3, otherAxis1 = (axis + 2) % 3;
            float below_sa = 2 * (d[other_axis_0] * d[otherAxis1] +
                                  (edge_t - node_bound.min[axis]) * (d[other_axis_0] + d[otherAxis1]));
            float above_sa = 2 * (d[other_axis_0] * d[otherAxis1] +
                                  (node_bound.max[axis] - edge_t) * (d[other_axis_0] + d[otherAxis1]));

            // Compute cost for split at _i_th edge
            float p_below = below_sa * inv_total_sa, pAbove = above_sa * inv_total_sa;
            float eb = (n_above == 0 || n_below == 0) ? empty_bonus : 0;
            float cost = traversal_cost + isect_cost * (1 - eb) * (p_below * n_below + pAbove * n_above);
            // Update best split if this is lowest cost so far
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_offset = i;
            }
        }
        if (edges[axis][i].type == EdgeType::Start)
            ++n_below;
    }
    ASSERT(n_below == n_primitives && n_above == 0);

    // Try to split along another axis if no good splits were found
    if (best_axis == -1 && retries < 2) {
        ++retries;
        axis = (axis + 1) % 3;
        goto retrySplit;
    }

    // Create leaf if no good splits were found
    if (best_cost > leaf_cost)
        ++bad_refines;
    if ((best_cost > 4 * leaf_cost && n_primitives < 16) || best_axis == -1 || bad_refines == 3) {
        nodes[node_num].init_leaf(prim_nums, &primitive_indices);
        return;
    }

    // Classify primitives with respect to split
    int n0 = 0, n1 = 0;
    for (int i = 0; i < best_offset; ++i)
        if (edges[best_axis][i].type == EdgeType::Start)
            prims0[n0++] = edges[best_axis][i].prim_num;
    for (int i = best_offset + 1; i < 2 * n_primitives; ++i)
        if (edges[best_axis][i].type == EdgeType::End)
            prims1[n1++] = edges[best_axis][i].prim_num;

    // Recursively initialize kd-tree node's children
    float t_split = edges[best_axis][best_offset].t;
    AABB3 bounds0 = node_bound, bounds1 = node_bound;
    bounds0.max[best_axis] = bounds1.min[best_axis] = t_split;
    build_recursive(node_num + 1, bounds0, all_prim_bounds, prims0.subspan(0, n0), depth - 1, edges, prims0,
                    prims1.subspan(n1), bad_refines);
    int above_child = next_free_node;
    nodes[node_num].init_interior(best_axis, above_child, t_split);
    build_recursive(above_child, bounds1, all_prim_bounds, prims1.subspan(0, n1), depth - 1, edges, prims0,
                    prims1.subspan(n1), bad_refines);
}

FreeFlightSample GaussianKdTreeAccel::sample_free_flight(Ray ray, float u_cdf, float u_seg,
                                                         SampleFreeFlightPayload &payload, bool request_tsat) const
{
    // Compute initial parametric range of ray inside kd-tree extent
    float tbound[2];
    if (!isect_ray_aabb(ray, total_bound, tbound)) {
        // Exit 0: early exit because didn't hit the bounding box.
        return FreeFlightSample{};
    }
    ray.tmin = tbound[0];
    ray.tmax = tbound[1];
    decode_stats_begin_traversal();

    // Prepare to traverse kd-tree for ray
    vec3 inv_dir(1 / ray.dir.x(), 1 / ray.dir.y(), 1 / ray.dir.z());
    RayBoundHelper rb(ray); // precomputed for the per-prim AABB pre-filter below
    KdNodeToVisit to_visit[max_to_visit];
    int to_visit_index = 0;
    // int nodes_visited = 0;

    // Traverse kd-tree nodes in order for ray
    FreeFlightSample sample;
    const KdTreeNode *node = &nodes[0];
    while (node) {
        // ++nodes_visited;
        if (!node->is_leaf()) {
            // Visit kd-tree interior node
            int axis = node->split_axis();
            // Get node child pointers for ray
            const KdTreeNode *first_child, *second_child;
            int below_first = ray.dir[axis] >= 0.0f;
            if (below_first) {
                first_child = node + 1;
                second_child = &nodes[node->above_child()];
            } else {
                first_child = &nodes[node->above_child()];
                second_child = node + 1;
            }
            // Compute parametric distance along ray to split plane
            float t_split = (node->split_pos() - ray.origin[axis]) * inv_dir[axis];
            if (std::isnan(t_split) || ray.tmax <= t_split) {
                node = first_child;
            } else if (ray.tmin >= t_split) {
                node = second_child;
            } else {
                // Enqueue _secondChild_ in todo list
                to_visit[to_visit_index].node = second_child;
                to_visit[to_visit_index].tmin = t_split;
                to_visit[to_visit_index].tmax = ray.tmax;
                ++to_visit_index;

                node = first_child;
                ray.tmax = t_split;
            }

        } else {
            // Check for intersections inside leaf node
            int n_primitives = node->n_primitives();
            // NOTE: there can be zero primitive leaf nodes.
            if (n_primitives == 1) {
                int idx_one = node->one_primitive_index;
                // Cheap AABB pre-filter (~30-40 cy) before the 121-cy ellipsoid test;
                // the AABB is a strict superset of the ellipsoid so AABB-miss => ellipsoid-miss.
                bool aabb_ok = true;
                if (aabb_prefilter) {
                    GSR_PROFILE_COUNT(aabb_tests);
                    aabb_ok = isect_ray_aabb(ray, prim_bounds[idx_one], rb);
                    if (aabb_ok) GSR_PROFILE_COUNT(aabb_passes);
                }
                if (!aabb_ok) {
                    // fall through to "grab next node"
                } else {
                    Gaussian p = prim(idx_one);
                    decode_stats_count(idx_one);
                    if (!is_self_occluded(ray, idx_one, p)) {
                        auto [hit, thit] = p.intersect_ellipsoid(ray);
                        // Intersection test range is limited to this node.
                        if (hit && !(thit[0] > ray.tmax || thit[1] < ray.tmin)) {
                            decode_stats_hit();
                            Ray r(ray.origin, ray.dir, std::max(thit[0], ray.tmin), std::min(thit[1], ray.tmax));
                            float pr_unsat;
                            if (p.alpha_type == AlphaInterpType::Raw) {
                                pr_unsat = 0.5f * p.ray_integral<true>(r);
                            } else if (p.alpha_type == AlphaInterpType::Scale) {
                                pr_unsat = p.ray_integral_scaled(r);
                            } else {
                                ASSERT(false, "Invalid alpha interpolation type.");
                            }
                            float pr = std::min(sample.cdf + pr_unsat, 1.0f) - sample.cdf;
                            if (u_cdf < sample.cdf + pr) {
                                sample.hit.t0 = r.tmin;
                                sample.hit.t1 = r.tmax;
                                sample.hit.prim_id = idx_one;
                                sample.pr = pr;
                                sample.gaussian = p;
                                if (u_cdf == 1.0f && request_tsat) {
                                    if (p.alpha_type == AlphaInterpType::Raw) {
                                        sample.tsat = p.invert_ray_integral<true>(r, pr);
                                    } else if (p.alpha_type == AlphaInterpType::Scale) {
                                        sample.tsat = p.invert_ray_integral_scaled(r, pr);
                                    }
                                }
                                // Exit 1: sampled a single-primitive leaf node.
                                return sample;
                            }
                            sample.cdf += pr;
                        }
                    }
                }
            } else if (n_primitives > 1) {
                GSR_PROFILE_COUNT(multi_prim_leaves);
                // TODO: optimize memory allocation.
                payload.clear();
                auto &candidates = payload.candidates;
                candidates.reserve(n_primitives);
                float pr_sum = 0.0f;
                for (int i = 0; i < n_primitives; ++i) {
                    int index = primitive_indices[node->primitive_indices_offset + i];
                    if (aabb_prefilter) {
                        GSR_PROFILE_COUNT(aabb_tests);
                        if (!isect_ray_aabb(ray, prim_bounds[index], rb)) {
                            continue;
                        }
                        GSR_PROFILE_COUNT(aabb_passes);
                    }
                    Gaussian p = prim(index);
                    decode_stats_count(index);
                    if (!is_self_occluded(ray, index, p)) {
                        auto [hit, thit] = p.intersect_ellipsoid(ray);
                        // Intersection test range is limited to this node.
                        if (hit && !(thit[0] > ray.tmax || thit[1] < ray.tmin)) {
                            decode_stats_hit();
                            Ray r(ray.origin, ray.dir, std::max(thit[0], ray.tmin), std::min(thit[1], ray.tmax));
                            float pr_unsat;
                            if (p.alpha_type == AlphaInterpType::Raw) {
                                pr_unsat = 0.5f * p.ray_integral<true>(r);
                            } else if (p.alpha_type == AlphaInterpType::Scale) {
                                pr_unsat = p.ray_integral_scaled(r);
                            } else {
                                ASSERT(false, "Invalid alpha interpolation type.");
                            }
                            pr_sum += pr_unsat;
                            candidates.push_back({Hit(r.tmin, r.tmax, index), pr_unsat, p});
                        }
                    }
                }
                bool ambiguous = sample.cdf + pr_sum > 1.0f;
                sweep_payload(ray, u_cdf, u_seg, payload, sample, ambiguous, request_tsat);
                if (sample) {
                    // Exit 2: sampled a multi-primitive leaf node.
                    return sample;
                }
            }

            // Grab next node to visit from todo list
            if (to_visit_index > 0) {
                --to_visit_index;
                node = to_visit[to_visit_index].node;
                ray.tmin = to_visit[to_visit_index].tmin;
                ray.tmax = to_visit[to_visit_index].tmax;
            } else
                break;
        }
    }
    // Exit 3: didn't sample anything (attenuated by the transmittance along the entire ray).
    return sample;
}

void GaussianKdTreeAccel::sweep_payload(const Ray &ray, float u_cdf, float u_seg, SampleFreeFlightPayload &payload,
                                        FreeFlightSample &sample, bool ambiguous, bool request_tsat) const
{
    auto &candidates = payload.candidates;
    if (!ambiguous) {
        for (const auto &cand : candidates) {
            if (u_cdf < sample.cdf + cand.pr) {
                sample.hit = cand.hit;
                sample.pr = cand.pr;
                sample.gaussian = cand.gaussian;
                // Exit 2a: sampled a non-ambiguous multi-primitive leaf node.
                return;
            }
            sample.cdf += cand.pr;
        }
    } else {
        GSR_PROFILE_COUNT(ambiguous_leaves);
        // Line sweeping for ambiguous intersections.
        // TODO: optimize memory allocation.
        auto &events = payload.sweepline_events;
        events.resize(2 * candidates.size());
        for (uint32_t i = 0; i < (uint32_t)candidates.size(); ++i) {
            const Hit &hit = candidates[i].hit;
            events[2 * i] = {hit.t0, {true, i}};
            events[2 * i + 1] = {hit.t1, {false, i}};
        }
        std::sort(events.begin(), events.end(), [](const auto &a, const auto &b) { return a.first < b.first; });

        auto &inflight = payload.sweepline_inflight;
        inflight.reserve(events.size());

        float tprev = events[0].first;
        for (auto e : events) {
            auto [tcurr, mark] = e;
            // Skip the first event and all coincident events
            if ((tprev != tcurr) && !inflight.empty()) {
                // Sample all inflight segments
                float cdf_before_seg = sample.cdf;
                float pr_if_selected = 0.0f;
                for (uint32_t inflight_cand_idx : inflight) {
                    const SampleFreeFlightPayload::Candidate &cand = candidates[inflight_cand_idx];
                    const Gaussian &p = cand.gaussian;
                    Ray r(ray.origin, ray.dir, tprev, tcurr);
                    float pr;
                    if (p.alpha_type == AlphaInterpType::Raw) {
                        pr = 0.5f * p.ray_integral<true>(r);
                    } else if (p.alpha_type == AlphaInterpType::Scale) {
                        pr = p.ray_integral_scaled(r);
                    } else {
                        ASSERT(false, "Invalid alpha interpolation type.");
                    }
                    if (!sample && u_cdf < sample.cdf + pr) {
                        sample.hit = cand.hit;
                        sample.gaussian = cand.gaussian;
                        pr_if_selected = pr;
                    }
                    sample.cdf += pr;
                }
                if (inflight.size() == 1) {
                    if (sample) {
                        // Exit 2b: sampled an ambiguous multi-primitive leaf node but a single segment.
                        sample.pr = 1.0f - cdf_before_seg;
                        if (u_cdf == 1.0f && request_tsat) {
                            const Gaussian &p = sample.gaussian;
                            Ray r(ray.origin, ray.dir, tprev, tcurr);
                            if (p.alpha_type == AlphaInterpType::Raw) {
                                sample.tsat = p.invert_ray_integral<true>(r, sample.pr);
                            } else if (p.alpha_type == AlphaInterpType::Scale) {
                                sample.tsat = p.invert_ray_integral_scaled(r, sample.pr);
                            }
                        }
                        return;
                    }
                } else if (sample.cdf <= 1.0f) {
                    if (sample) {
                        // Exit 2c: sampled an ambiguous multi-primitive leaf node but a non-ambiguous multi-segment.
                        sample.pr = pr_if_selected;
                        if (u_cdf == 1.0f && request_tsat) {
                            const Gaussian &p = sample.gaussian;
                            Ray r(ray.origin, ray.dir, tprev, tcurr);
                            if (p.alpha_type == AlphaInterpType::Raw) {
                                sample.tsat = p.invert_ray_integral<true>(r, sample.pr);
                            } else if (p.alpha_type == AlphaInterpType::Scale) {
                                sample.tsat = p.invert_ray_integral_scaled(r, sample.pr);
                            }
                        }
                        return;
                    }
                } else {
                    // Exit 2d: sampled an ambiguous multi-primitive leaf node and an ambiguous multi-segment.
                    sample.cdf = cdf_before_seg;
                    sample.hit = {};
                    float tsat =
                        solve_ambiguous_segments(payload, Ray(ray.origin, ray.dir, tprev, tcurr), u_cdf - sample.cdf);

                    float cdf_seg = std::lerp(sample.cdf, u_cdf, u_seg);
                    uint32_t count = 0;
                    for (uint32_t inflight_cand_idx : inflight) {
                        const SampleFreeFlightPayload::Candidate &cand = candidates[inflight_cand_idx];
                        const Gaussian &p = cand.gaussian;
                        // float pr = 0.5f * p.ray_integral<true>(Ray(ray.origin, ray.dir, tprev, tsat));
                        float pr;
                        if (p.alpha_type == AlphaInterpType::Raw) {
                            pr = 0.5f * p.ray_integral<true>(Ray(ray.origin, ray.dir, tprev, tsat));
                        } else if (p.alpha_type == AlphaInterpType::Scale) {
                            pr = p.ray_integral_scaled(Ray(ray.origin, ray.dir, tprev, tsat));
                        } else {
                            ASSERT(false, "Invalid alpha interpolation type.");
                        }
                        if (count == inflight.size() - 1 || cdf_seg < sample.cdf + pr) {
                            sample.hit = cand.hit;
                            sample.gaussian = cand.gaussian;
                            sample.pr = pr;
                            if (u_cdf == 1.0f && u_seg == 1.0f && request_tsat) {
                                sample.tsat = tsat;
                            }
                            return;
                        }
                        sample.cdf += pr;
                        ++count;
                    }
                }
            }
            if (mark.begin) {
                inflight.insert(mark.cand_idx);
            } else {
                inflight.erase(mark.cand_idx);
            }
            tprev = tcurr;
        }
    }
}

template <typename Func>
inline float newton_bisection(float x0, float x1, Func f, int max_iter, float xeps = 1e-6f, float feps = 1e-6f)
{
    // Check function endpoints for roots
    thread_monitor_check(x0 < x1);
    float fx0 = f(x0).first, fx1 = f(x1).first;
    if (std::abs(fx0) < feps)
        return x0;
    if (std::abs(fx1) < feps)
        return x1;
    bool start_is_negative = fx0 < 0;

    // Set initial midpoint using linear approximation of _f_
    float x_mid = x0 + (x1 - x0) * -fx0 / (fx1 - fx0);

    float fx_best_abs = inf;
    float x_best = x_mid;

    for (; max_iter >= 0; --max_iter) {
        GSR_PROFILE_COUNT(newton_iter_total);
        // Fall back to bisection if _xMid_ is out of bounds
        if (!(x0 < x_mid && x_mid < x1)) {
            x_mid = (x0 + x1) / 2;
        }

        // Evaluate function and narrow bracket range _[x0, x1]_
        std::pair<float, float> fx_mid = f(x_mid);
        thread_monitor_check(std::isfinite(fx_mid.first) && std::isfinite(fx_mid.second));
        if (start_is_negative == (fx_mid.first < 0)) {
            x0 = x_mid;
        } else {
            x1 = x_mid;
        }

        // Stop the iteration if converged
        float fx_mid_abs = std::abs(fx_mid.first);
        if ((x1 - x0) < xeps || fx_mid_abs < feps) {
            return x_mid;
        }

        if (fx_mid_abs < fx_best_abs) {
            fx_best_abs = fx_mid_abs;
            x_best = x_mid;
        }

        // Perform a Newton step
        x_mid -= fx_mid.first / fx_mid.second;
    }
    return x_best;
}

float GaussianKdTreeAccel::solve_ambiguous_segments(const SampleFreeFlightPayload &payload, const Ray &ray,
                                                    float y) const
{
    GSR_PROFILE_COUNT(solve_ambiguous_calls);
    // The function is monotonically increasing and there must be exactly one solution in [tmin, tmax].
    thread_monitor_check(ray.tmax >= ray.tmin);
    if (ray.tmin == ray.tmax) {
        return ray.tmin;
    }

    auto &candidates = payload.candidates;
    auto &inflight = payload.sweepline_inflight;
    // if (inflight.size() == 1) {
    //     uint32_t inflight_prim_id = candidates[*inflight.begin()].first.prim_id;
    //     const Gaussian &p = primitives[inflight_prim_id];
    //     return p.invert_ray_integral<true>(ray, y);
    // }

    auto f = [&](float t) -> std::pair<float, float> {
        float value = 0.0f;
        float deriv = 0.0f;
        vec3 x = ray(t);
        for (uint32_t inflight_cand_idx : inflight) {
            const Gaussian &p = candidates[inflight_cand_idx].gaussian;

            if (p.alpha_type == AlphaInterpType::Raw) {
                float pr = 0.5f * p.ray_integral<true>(Ray(ray.origin, ray.dir, ray.tmin, t));
                value += pr;
                deriv += 0.5f * p.eval<true>(x);
            } else if (p.alpha_type == AlphaInterpType::Scale) {
                float pr = p.ray_integral_scaled(Ray(ray.origin, ray.dir, ray.tmin, t));
                value += pr;
                deriv += p.eval_scaled(x, ray.dir);
            } else {
                ASSERT(false, "Invalid alpha interpolation type.");
                std::abort();
            }
        }
        value -= y;
        return {value, deriv};
    };

    return newton_bisection(ray.tmin, ray.tmax, f, 10, 1e-6f, 1e-4f);
}

FreeFlightSample GaussianKdTreeAccel::sample_free_flight_naive(const Ray &ray, float u_cdf, float u_seg,
                                                               SampleFreeFlightPayload &payload) const
{
    payload.clear();
    float pr_sum = 0.0f;
    intersect_all(ray, [&](const Hit &hit, const Gaussian &p) {
        float pr_unsat = 0.5f * p.ray_integral<true>(Ray(ray.origin, ray.dir, hit.t0, hit.t1));
        pr_sum += pr_unsat;
        payload.candidates.push_back({hit, pr_unsat, p});
        return true;
    });

    FreeFlightSample sample;
    bool ambiguous = pr_sum > 1.0f;
    sweep_payload(ray, u_cdf, u_seg, payload, sample, ambiguous, false);
    return sample;
}

void GaussianScene::build_accel(int isect_cost, int traversal_cost, float empty_bonus, int max_prims, int max_depth,
                                 bool use_memo, bool aabb_prefilter)
{
    accel = std::make_unique<GaussianKdTreeAccel>(*scene, isect_cost, traversal_cost, empty_bonus, max_prims, max_depth,
                                                  use_memo, aabb_prefilter);
}

std::pair<FreeFlightSample, GaussianMaterial> GaussianScene::sample_free_flight(const Ray &ray, float u_cdf,
                                                                                 float u_seg,
                                                                                 SampleFreeFlightPayload &payload,
                                                                                 bool naive) const
{
    GSR_PROFILE_COUNT(free_flight_calls);
    FreeFlightSample sample;
    if (!naive) {
        sample = accel->sample_free_flight(ray, u_cdf, u_seg, payload);
    } else {
        sample = accel->sample_free_flight_naive(ray, u_cdf, u_seg, payload);
    }
    if (sample) GSR_PROFILE_COUNT(free_flight_hits);

    if (sample) {
        const Gaussian &p = sample.gaussian;
        // TODO: temporary quick fix.
        {
            auto [hit, thit] = p.intersect_ellipsoid(ray);
            ASSERT(hit);
            sample.hit.t0 = thit[0];
            sample.hit.t1 = thit[1];
        }
        GaussianMaterial mat = scene->decode_material(sample.hit.prim_id);
        if (material_editor) {
            vec3 hit_pos = ray(sample.hit.t0);
            material_editor->edit(hit_pos, ray.dir, p, mat);
        }
        return {sample, mat};
    }
    return {sample, GaussianMaterial()};
}

float GaussianScene::eval_tr(const Ray &ray, ks::RNG *rng) const
{
    GSR_PROFILE_COUNT(eval_tr_calls);
    bool terminated_early = false;
    bool terminated_rr = false;
    float tr = 1.0f;
    accel->intersect_all(ray, [&](const Hit &hit, const Gaussian &p) {
        Ray r(ray.origin, ray.dir, hit.t0, hit.t1);
        if (p.alpha_type == AlphaInterpType::Raw) {
            tr -= 0.5f * p.ray_integral<true>(r);
        } else if (p.alpha_type == AlphaInterpType::Scale) {
            float pr = p.ray_integral_scaled(r);
            tr -= pr;
        } else {
            ASSERT(false, "Invalid alpha interpolation type.");
        }

        if (tr <= 0.0f) {
            terminated_early = true;
            return false;
        }

        // Russian roulette.
        if (rng) {
            constexpr float rr_threshold = 0.1f;
            if (tr < rr_threshold) {
                constexpr float q = 0.75f;
                if (rng->next() < q) {
                    tr = 0.0f;
                    terminated_rr = true;
                } else {
                    tr /= (1.0f - q);
                }
            }
        }
        return tr > 0.0f;
    });

    if (terminated_early)
        GSR_PROFILE_COUNT(eval_tr_early_exit);
    else if (terminated_rr)
        GSR_PROFILE_COUNT(eval_tr_rr_kill);
    else
        GSR_PROFILE_COUNT(eval_tr_full_walks);

    return std::max(tr, 0.0f);
}

std::pair<float, GaussianMaterial> GaussianScene::sample_free_flight_exp_decomp(const ks::Ray &ray, ks::RNG &rng) const
{
    float thit = inf;
    uint32_t prim_id = uint32_t(~0);
    accel->intersect_all(
        ray,
        [&](const Hit &hit, const Gaussian &p) {
            if (thit <= hit.t0) {
                return true;
            }
            Ray r(ray.origin, ray.dir, hit.t0, hit.t1);
            float u_cdf = rng.next();
            float cdf_seg = 0.0f;
            if (p.alpha_type == AlphaInterpType::Raw) {
                cdf_seg = 1.0f - std::exp(-p.ray_integral<true>(r));
            } else if (p.alpha_type == AlphaInterpType::Scale) {
                cdf_seg = p.ray_integral_scaled(r);
            }
            if (u_cdf < cdf_seg) {
                // same as 1 - u_cdf but avoid rounding to 1.
                float thit_curr = 0.0f;
                if (p.alpha_type == AlphaInterpType::Raw) {
                    thit_curr = p.invert_ray_integral<true>(r, -std::log(u_cdf));
                } else if (p.alpha_type == AlphaInterpType::Scale) {
                    thit_curr = p.invert_ray_integral_scaled(r, u_cdf);
                    // float expo = -std::log(1 - u_cdf);
                    // thit_curr = p.invert_ray_integral_scaled(r, expo);
                }
                if (thit_curr < thit) {
                    thit = thit_curr;
                    prim_id = hit.prim_id;
                }
            }
            return true;
        },
        [&]() {
            //
            return thit == inf;
        });

    if (thit < inf) {
        GaussianMaterial mat = scene->decode_material(prim_id);
        if (material_editor) {
            vec3 hit_pos = ray(thit);
            material_editor->edit(hit_pos, ray.dir, scene->decode_gaussian(prim_id), mat);
        }
        return {thit, mat};
    }
    return {inf, GaussianMaterial()};
}

float GaussianScene::eval_tr_exp(const Ray &ray, ks::RNG *rng) const
{
    float tr = 1.0f;
    accel->intersect_all(ray, [&](const Hit &hit, const Gaussian &p) {
        Ray r(ray.origin, ray.dir, hit.t0, hit.t1);
        float tr_curr = 0.0f;
        if (p.alpha_type == AlphaInterpType::Raw) {
            tr_curr = std::exp(-p.ray_integral<true>(r));
        } else if (p.alpha_type == AlphaInterpType::Scale) {
            tr_curr = 1.0f - p.ray_integral_scaled(r);
        }

        tr *= tr_curr;

        if (tr <= 0.0f) {
            return false;
        }

        // Russian roulette.
        if (rng) {
            constexpr float rr_threshold = 0.1f;
            if (tr < rr_threshold) {
                constexpr float q = 0.75f;
                if (rng->next() < q) {
                    tr = 0.0f;
                } else {
                    tr /= (1.0f - q);
                }
            }
        }
        return tr > 0.0f;
    });

    return std::max(tr, 0.0f);
}

struct CPURendererThreadPayload
{
    SampleFreeFlightPayload sff;
};

void CPURenderer::run(const CPURendererInput &in)
{
    RenderTargetArgs rt_args;
    rt_args.width = in.render_width;
    rt_args.height = in.render_height;
    rt_args.backdrop = in.backdrop;
    if (in.output_albedo)
        rt_args.add_aov<3>("albedo");
    RenderTarget2 rt(rt_args);

    Combinable<CPURendererThreadPayload> payloads;

    int full_render_width = in.render_width;
    int full_render_height = in.render_height;
    int crop_render_start_x = 0;
    int crop_render_start_y = 0;
    int crop_render_width = full_render_width;
    int crop_render_height = full_render_height;
    if (in.crop_width > 0 && in.crop_height > 0) {
        crop_render_start_x = std::max(in.crop_start_x, 0);
        crop_render_start_y = std::max(in.crop_start_y, 0);
        crop_render_width = std::min(in.crop_width, full_render_width - crop_render_start_x);
        crop_render_height = std::min(in.crop_height, full_render_height - crop_render_start_y);
    }

    for (int s_interval_start = 0; s_interval_start < in.spp; s_interval_start += in.spp_prog_interval) {
        int spp_batch = std::min(in.spp_prog_interval, in.spp - s_interval_start);
        int s_interval_end = s_interval_start + spp_batch;
        parallel_tile_2d(crop_render_width, crop_render_height, [&](int offset_x, int offset_y) {
            GSR_PROFILE_SCOPE(PS_TOTAL);
            int pixel_x = crop_render_start_x + offset_x;
            int pixel_y = crop_render_start_y + offset_y;
            cpu_renderer_thread_monitor.record_pixel(pixel_x, pixel_y);

            auto &pl = payloads.local();
            for (int s = s_interval_start; s < s_interval_end; ++s) {
                cpu_renderer_thread_monitor.record_sample_idx(s);

                PTRenderSampler sampler(arr2u(in.render_width, in.render_height), arr2u(pixel_x, pixel_y), in.spp, s,
                                        in.rng_seed);

                vec2 pixel_sample_offset = in.spp == 1 ? vec2::Zero() : in.pixel_filter->sample(sampler.sobol.next2d());
                vec2 pixel_sample_pos = (vec2(pixel_x + 0.5f, pixel_y + 0.5f) + pixel_sample_offset)
                                            .cwiseQuotient(vec2(in.render_width, in.render_height));
                Ray ray = in.camera->spawn_ray(pixel_sample_pos, vec2i(in.render_width, in.render_height), 1);

                color3 albedo = color3::Zero();
                auto [hit, L] = trace_pt(in, RayEx(ray), pl, sampler, in.output_albedo ? &albedo : nullptr);
                if (hit) {
                    RenderTargetPixel pixel;
                    pixel.main = L;
                    if (in.output_albedo)
                        pixel.aov3 = {&albedo, 1};
                    rt.add(pixel_x, pixel_y, 1.0f, pixel);
                } else {
                    rt.add_miss(pixel_x, pixel_y);
                }
            }
        });

        if (in.prog_interval_callback) {
            in.prog_interval_callback(rt, s_interval_end);
        }
    }
}

std::pair<bool, ks::color3> CPURenderer::trace_pt(const CPURendererInput &in, RayEx ray, CPURendererThreadPayload &pl,
                                                  ks::PTRenderSampler &sampler, ks::color3 *albedo_out) const
{
    // TODO: make this better...
    // if in.bounce_offset < 0: bounce_offset is off and normal_filter_threshold = -in.bounce_offset
    // if in.bounce_offset > 0: bounce_offset = in.bounce_offset and normal_filter_threshold is off
    float bounce_offset = std::max(in.bounce_offset, 0.0f);
    float normal_filter_threshold = in.bounce_offset;
    //

    const GaussianScene &scene = *in.scene;

    if (albedo_out)
        *albedo_out = color3::Zero();

    color3 L = color3::Zero();
    color3 beta = color3::Ones();
    float pdf_wi_phase = 0.0f;
    for (int bounce = 0; bounce < in.bounces + 1; ++bounce) {
        cpu_renderer_thread_monitor.record_bounce(bounce);

        float u_cdf = sampler.sobol.next();
        float u_seg = sampler.sobol.next();
        auto [sample, material] = scene.sample_free_flight(ray, u_cdf, u_seg, pl.sff, in.naive_sample_free_flight);

        if (!sample) {
            // Unidirectional (bsdf/phase function sampling) strategy
            for (auto [light_index, sky] : in.light_sampler->get_sky_lights()) {
                vec3 wi = ray->dir.normalized();
                color3 Le = sky->eval(wi);
                if (bounce == 0) {
                    if (in.include_background) {
                        L += beta * Le;
                    }
                } else {
                    float pr_light = in.light_sampler->probability(light_index);
                    float pdf_wi_light = sky->pdf(ray->origin, wi, inf);
                    float mis_weight = power_heur(pdf_wi_phase, pdf_wi_light * pr_light);
                    color3 beta_uni = Le * mis_weight;
                    thread_monitor_check(beta_uni.allFinite());
                    if (bounce >= 2 && in.clamp_indirect > 0.0f) {
                        beta_uni = beta_uni.cwiseMin(color3::Constant(in.clamp_indirect));
                    }
                    L += beta * beta_uni;
                }
            }
            if (bounce == 0 && !in.include_background) {
                return {false, color3::Zero()};
            }
            break;
        }

        // Denoiser albedo guide: capture the first-bounce base color, mirroring
        // the GPU path (forward_renderer.slang `denoise_aux_albedo`).
        if (bounce == 0 && albedo_out) {
            *albedo_out = material.closure.basecolor.cwiseMax(color3::Zero()).cwiseMin(color3::Ones());
        }

        // Gaussian lights / self emission
        if (material.light_index >= 0) {
            // Assume only gaussian lights + sky lights.
            const GaussianLight *light =
                static_cast<const GaussianLight *>(in.light_sampler->get(material.light_index));
            vec3 wi = ray->dir.normalized();
            float wi_dist;
            // already hit
            color3 Le = light->Le;
            if (bounce == 0) {
                L += beta * Le;
            } else {
                thread_monitor_check(material.light_index >= 0);
                float pr_light = in.light_sampler->probability(material.light_index);
                // A light can be too small or too un-important to cause this to underflow.
                // In this case we treat it as a delta light and ignore the unidirectional strategy.
                if (pr_light > 0.0f) {
                    float pdf_wi_light = light->pdf(ray->origin, wi, sample.hit.t0); // TODO: Also fix this?
                    float mis_weight = power_heur(pdf_wi_phase, pdf_wi_light * pr_light);
                    color3 beta_uni = Le * mis_weight;
                    thread_monitor_check(beta_uni.allFinite());
                    if (bounce >= 2 && in.clamp_indirect > 0.0f) {
                        beta_uni = beta_uni.cwiseMin(color3::Constant(in.clamp_indirect));
                    }
                    L += beta * beta_uni;
                }
            }
        }

        if (bounce == in.bounces) {
            break;
        }

        vec3 wo = -ray->dir;
        uint32_t prim_id = sample.hit.prim_id;
        const Gaussian &p = sample.gaussian;

        // TODO: Fix this!!!!
        // vec3 hit_start_pos = (p.mu - ray->origin).dot(ray->dir) * ray->dir + ray->origin;
        vec3 hit_start_pos = ray.r(sample.hit.t0);

        // NEE (light sampling) strategy
        color3 beta_nee = next_event_estimate(in, sample, material, hit_start_pos, wo, pl, sampler);
        if (bounce >= 1 && in.clamp_indirect > 0.0f) {
            beta_nee = beta_nee.cwiseMin(color3::Constant(in.clamp_indirect));
        }
        L += beta * beta_nee;

        vec3 wi_next_bounce;
        color3 beta_phase =
            material.sample(wo, wi_next_bounce, sampler.sobol.next2d(), sampler.sobol.next(), sampler.sobol.next2d());
        if (beta_phase.isZero()) {
            break;
        }
        pdf_wi_phase = material.mis_pdf(wo, wi_next_bounce);

        beta *= beta_phase;
        ray = RayEx(hit_start_pos, wi_next_bounce, bounce_offset, inf, prim_id, p, normal_filter_threshold);

        // Russian roulette
        if (beta.maxCoeff() < 1.0f && bounce >= 1) {
            float q = std::max(0.0f, 1.0f - beta.maxCoeff());
            if (sampler.sobol.next() < q)
                break;
            beta /= 1.0f - q;
            thread_monitor_check(beta.allFinite());
        }
    }

    return {true, L};
}

color3 CPURenderer::next_event_estimate(const CPURendererInput &in, const FreeFlightSample &ff,
                                        const GaussianMaterial &material, const vec3 &hit_pos, const vec3 &wo,
                                        CPURendererThreadPayload &pl, PTRenderSampler &sampler) const
{
    // TODO: make this better...
    // if in.bounce_offset < 0: bounce_offset is off and normal_filter_threshold = -in.bounce_offset
    // if in.bounce_offset > 0: bounce_offset = in.bounce_offset and normal_filter_threshold is off
    float bounce_offset = std::max(in.bounce_offset, 0.0f);
    float normal_filter_threshold = in.bounce_offset;
    //

    float pr_light;
    auto [_, light] = in.light_sampler->sample(sampler.sobol.next(), pr_light);
    bool delta_light = light->delta();

    uint32_t prim_id = ff.hit.prim_id;
    const Gaussian &p = ff.gaussian;

    vec3 wi;
    float wi_dist;
    float pdf_wi_light;
    vec2 u_light = sampler.sobol.next2d();
    color3 Le_beta = light->sample(hit_pos, u_light, wi, wi_dist, pdf_wi_light);

    color3 beta_nee = color3::Zero();
    if (!Le_beta.isZero()) {
        color3 fp = material.eval(wo, wi, sampler.rng);
        float pdf_wi_phase = material.mis_pdf(wo, wi);
        if (!fp.isZero()) {
            RayEx tr_ray(hit_pos, wi, bounce_offset, wi_dist, prim_id, p, normal_filter_threshold);
            float tr = in.ignore_light_occlusion ? 1.0f : in.scene->eval_tr(tr_ray, &sampler.rng);

            float mis_weight = 1.0f;
            if (!delta_light) {
                mis_weight = power_heur(pdf_wi_light * pr_light, pdf_wi_phase);
            }
            beta_nee = tr * Le_beta * fp * mis_weight / pr_light;
            thread_monitor_check(beta_nee.allFinite());
        }
    }

    return beta_nee;
}

void CPURendererExponential::run(const CPURendererInput &in)
{
    RenderTargetArgs rt_args;
    rt_args.width = in.render_width;
    rt_args.height = in.render_height;
    rt_args.backdrop = in.backdrop;
    RenderTarget2 rt(rt_args);

    int full_render_width = in.render_width;
    int full_render_height = in.render_height;
    int crop_render_start_x = 0;
    int crop_render_start_y = 0;
    int crop_render_width = full_render_width;
    int crop_render_height = full_render_height;
    if (in.crop_width > 0 && in.crop_height > 0) {
        crop_render_start_x = std::max(in.crop_start_x, 0);
        crop_render_start_y = std::max(in.crop_start_y, 0);
        crop_render_width = std::min(in.crop_width, full_render_width - crop_render_start_x);
        crop_render_height = std::min(in.crop_height, full_render_height - crop_render_start_y);
    }

    for (int s_interval_start = 0; s_interval_start < in.spp; s_interval_start += in.spp_prog_interval) {
        int spp_batch = std::min(in.spp_prog_interval, in.spp - s_interval_start);
        int s_interval_end = s_interval_start + spp_batch;
        parallel_tile_2d(crop_render_width, crop_render_height, [&](int offset_x, int offset_y) {
            int pixel_x = crop_render_start_x + offset_x;
            int pixel_y = crop_render_start_y + offset_y;
            cpu_renderer_thread_monitor.record_pixel(pixel_x, pixel_y);

            for (int s = s_interval_start; s < s_interval_end; ++s) {
                cpu_renderer_thread_monitor.record_sample_idx(s);

                PTRenderSampler sampler(arr2u(in.render_width, in.render_height), arr2u(pixel_x, pixel_y), in.spp, s,
                                        in.rng_seed);

                vec2 pixel_sample_offset = in.spp == 1 ? vec2::Zero() : in.pixel_filter->sample(sampler.sobol.next2d());
                vec2 pixel_sample_pos = (vec2(pixel_x + 0.5f, pixel_y + 0.5f) + pixel_sample_offset)
                                            .cwiseQuotient(vec2(in.render_width, in.render_height));
                Ray ray = in.camera->spawn_ray(pixel_sample_pos, vec2i(in.render_width, in.render_height), 1);

                auto [hit, L] = trace_pt(in, ray, sampler);
                if (hit) {
                    RenderTargetPixel pixel;
                    pixel.main = L;
                    rt.add(pixel_x, pixel_y, 1.0f, pixel);
                } else {
                    rt.add_miss(pixel_x, pixel_y);
                }
            }
        });

        if (in.prog_interval_callback) {
            in.prog_interval_callback(rt, s_interval_end);
        }
    }
}

std::pair<bool, ks::color3> CPURendererExponential::trace_pt(const CPURendererInput &in, ks::Ray ray,
                                                             ks::PTRenderSampler &sampler) const
{
    const GaussianScene &scene = *in.scene;

    color3 L = color3::Zero();
    color3 beta = color3::Ones();
    float pdf_wi_phase = 0.0f;

    for (int bounce = 0; bounce < in.bounces + 1; ++bounce) {
        cpu_renderer_thread_monitor.record_bounce(bounce);
        auto [thit, material] = scene.sample_free_flight_exp_decomp(ray, sampler.rng);

        if (thit == inf) {
            // Unidirectional (bsdf/phase function sampling) strategy
            for (auto [light_index, sky] : in.light_sampler->get_sky_lights()) {
                vec3 wi = ray.dir.normalized();
                color3 Le = sky->eval(wi);
                if (bounce == 0) {
                    if (in.include_background) {
                        L += beta * Le;
                    }
                } else {
                    float pr_light = in.light_sampler->probability(light_index);
                    float pdf_wi_light = sky->pdf(ray.origin, wi, inf);
                    float mis_weight = power_heur(pdf_wi_phase, pdf_wi_light * pr_light);
                    color3 beta_uni = Le * mis_weight;
                    thread_monitor_check(beta_uni.allFinite());
                    if (bounce >= 2 && in.clamp_indirect > 0.0f) {
                        beta_uni = beta_uni.cwiseMin(color3::Constant(in.clamp_indirect));
                    }
                    L += beta * beta_uni;
                }
            }
            if (bounce == 0 && !in.include_background) {
                return {false, color3::Zero()};
            }
            break;
        }
        // Gaussian lights / self emission
        if (material.light_index >= 0) {
            // Assume only gaussian lights + sky lights.
            const GaussianLight *light =
                static_cast<const GaussianLight *>(in.light_sampler->get(material.light_index));
            vec3 wi = ray.dir.normalized();
            float wi_dist;
            // already hit
            color3 Le = light->Le;
            if (bounce == 0) {
                L += beta * Le;
            } else {
                thread_monitor_check(material.light_index >= 0);
                float pr_light = in.light_sampler->probability(material.light_index);
                // A light can be too small or too un-important to cause this to underflow.
                // In this case we treat it as a delta light and ignore the unidirectional strategy.
                if (pr_light > 0.0f) {
                    float pdf_wi_light = light->pdf(ray.origin, wi, thit); // TODO: Also fix this?
                    float mis_weight = power_heur(pdf_wi_phase, pdf_wi_light * pr_light);
                    color3 beta_uni = Le * mis_weight;
                    thread_monitor_check(beta_uni.allFinite());
                    if (bounce >= 2 && in.clamp_indirect > 0.0f) {
                        beta_uni = beta_uni.cwiseMin(color3::Constant(in.clamp_indirect));
                    }
                    L += beta * beta_uni;
                }
            }
        }

        if (bounce == in.bounces) {
            break;
        }

        vec3 wo = -ray.dir;
        vec3 hit_pos = ray(thit);

        // NEE (light sampling) strategy
        color3 beta_nee = next_event_estimate(in, material, hit_pos, wo, sampler);
        if (bounce >= 1 && in.clamp_indirect > 0.0f) {
            beta_nee = beta_nee.cwiseMin(color3::Constant(in.clamp_indirect));
        }
        L += beta * beta_nee;

        vec3 wi_next_bounce;
        color3 beta_phase =
            material.sample(wo, wi_next_bounce, sampler.sobol.next2d(), sampler.sobol.next(), sampler.sobol.next2d());
        if (beta_phase.isZero()) {
            break;
        }
        pdf_wi_phase = material.mis_pdf(wo, wi_next_bounce);

        beta *= beta_phase;
        ray = Ray(hit_pos, wi_next_bounce, in.bounce_offset, inf);

        // Russian roulette
        if (beta.maxCoeff() < 1.0f && bounce >= 1) {
            float q = std::max(0.0f, 1.0f - beta.maxCoeff());
            if (sampler.sobol.next() < q)
                break;
            beta /= 1.0f - q;
            thread_monitor_check(beta.allFinite());
        }
    }

    return {true, L};
}

color3 CPURendererExponential::next_event_estimate(const CPURendererInput &in, const GaussianMaterial &material,
                                                   const vec3 &hit_pos, const vec3 &wo, PTRenderSampler &sampler) const
{
    float pr_light;
    auto [_, light] = in.light_sampler->sample(sampler.sobol.next(), pr_light);
    bool delta_light = light->delta();

    vec3 wi;
    float wi_dist;
    float pdf_wi_light;
    vec2 u_light = sampler.sobol.next2d();
    color3 Le_beta = light->sample(hit_pos, u_light, wi, wi_dist, pdf_wi_light);

    color3 beta_nee = color3::Zero();
    if (!Le_beta.isZero()) {
        color3 fp = material.eval(wo, wi, sampler.rng);
        float pdf_wi_phase = material.mis_pdf(wo, wi);
        if (!fp.isZero()) {
            RayEx tr_ray(hit_pos, wi, in.bounce_offset, wi_dist);
            float tr = in.ignore_light_occlusion ? 1.0f : in.scene->eval_tr_exp(tr_ray, &sampler.rng);

            float mis_weight = 1.0f;
            if (!delta_light) {
                mis_weight = power_heur(pdf_wi_light * pr_light, pdf_wi_phase);
            }
            beta_nee = tr * Le_beta * fp * mis_weight / pr_light;
            thread_monitor_check(beta_nee.allFinite());
        }
    }

    return beta_nee;
}

// Parse a NeRF-style transforms_*.json into a list of cameras for batch rendering.
// `cameras_out` gets one Camera per frame (built at the given aspect); `names_out`
// gets each frame's output stem (basename of "file_path", no extension).
static bool load_batch_cameras(const fs::path &json_path, float aspect, std::vector<Camera> &cameras_out,
                               std::vector<std::string> &names_out)
{
    std::ifstream fjson(json_path);
    if (!fjson) {
        get_default_logger().error("[render_cpu] cannot open camera_transforms json: {}", json_path.string());
        return false;
    }
    nlohmann::json data;
    try {
        data = nlohmann::json::parse(fjson);
    } catch (const std::exception &e) {
        get_default_logger().error("[render_cpu] failed to parse camera_transforms json: {}", e.what());
        return false;
    }
    float camera_angle_x = data["camera_angle_x"].get<float>();
    float vfov = 2.0f * std::atan((1.0f / aspect) * std::tan(0.5f * camera_angle_x));
    const nlohmann::json &frames = data["frames"];
    cameras_out.clear();
    names_out.clear();
    cameras_out.reserve(frames.size());
    names_out.reserve(frames.size());
    for (const auto &frame : frames) {
        // transform_matrix is the row-major c2w in Blender convention; ks::Camera
        // consumes it directly (no axis flip), matching the guided trainer.
        const nlohmann::json &c2w_j = frame["transform_matrix"];
        mat4 c2w;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                c2w(r, c) = c2w_j[r][c].get<float>();
            }
        }
        cameras_out.emplace_back(Transform(c2w), vfov, aspect);
        names_out.push_back(fs::path(frame["file_path"].get<std::string>()).stem().string());
    }
    return true;
}

// Save a batch render target as an 8-bit sRGB PNG (<png_prefix>.png). With a
// non-null `denoiser` the composited image is OptiX-denoised (albedo AOV as
// guide) before sRGB encoding; otherwise the raw composite is written. The
// encoding (clamp + linear->sRGB, no tonemap) matches composite_and_save_to_png.
static void save_batch_png(const RenderTarget2 &rt, OfflineDenoiser *denoiser, const fs::path &png_prefix)
{
    if (!denoiser) {
        rt.composite_and_save_to_png(png_prefix, std::string(), nullptr);
        return;
    }
    uint32_t n = rt.width * rt.height;
    std::vector<float> color_f4(n * 4), albedo_f4(n * 4), denoised_f4(n * 4);
    rt.composite_main_to_float4(color_f4.data());
    bool has_albedo = rt.composite_aov3_to_float4("albedo", albedo_f4.data());
    if (!denoiser->denoise(color_f4.data(), has_albedo ? albedo_f4.data() : nullptr, denoised_f4.data())) {
        get_default_logger().error("[render_cpu] batch denoise failed; saving raw image");
        rt.composite_and_save_to_png(png_prefix, std::string(), nullptr);
        return;
    }
    std::vector<uint8_t> png(n * 3);
    for (uint32_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            png[3 * i + d] =
                (uint8_t)std::clamp(std::floor(linear_to_srgb(denoised_f4[4 * i + d]) * 255.0f), 0.0f, 255.0f);
        }
    }
    fs::path png_path = png_prefix;
    png_path += ".png";
    ks::save_to_png(reinterpret_cast<const std::byte *>(png.data()), rt.width, rt.height, 3, png_path);
}

void render_cpu(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    require_task_keys(args, "render_cpu", {"render_width", "render_height", "bounces", "spp"});

    const GaussianSceneAsset *scene_asset;
    bool need_delete_scene_asset = false;

    if (args.contains("scene")) {
        scene_asset = args.asset_table().get<GaussianSceneAsset>(args.load_string("scene"));
    } else {
        need_delete_scene_asset = true;
        scene_asset = create_gaussian_scene_asset(args["load_scene"]).release();
    }

    // Old configs may still set kdtree_tracing; the kd-tree is now the only CPU path.
    if (args.contains("kdtree_tracing") && !args.load_bool("kdtree_tracing")) {
        get_default_logger().warn("[render_cpu] kdtree_tracing = false is no longer supported (the Embree path was "
                                  "removed); rendering with the kd-tree.");
    }

    GaussianScene scene;

    // Optional `[accel]` block lets the TOML override the kd-tree SAH params + memo gate.
    // Defaults match the constructor defaults so omitting the block preserves prior behavior.
    int accel_isect_cost = 5, accel_traversal_cost = 1, accel_max_prims = 1, accel_max_depth = -1;
    float accel_empty_bonus = 0.5f;
    // Content-driven defaults for memo and aabb_prefilter: measured to be net wins on the
    // compressed path (decode is expensive; cache + early reject pay off) and net losses on
    // the uncompressed path (gaussians[id] load is already fast; both add per-visit overhead
    // that exceeds savings). At fan scale: compressed 1.94x with both on; uncompressed
    // regresses ~37% with both on. TOML can override via `accel.use_memo` / `accel.aabb_prefilter`.
    bool accel_use_memo = scene_asset->has_compressed();
    bool accel_aabb_prefilter = scene_asset->has_compressed();
    if (args.contains("accel")) {
        auto a = args["accel"];
        accel_isect_cost = a.load_integer("isect_cost", accel_isect_cost);
        accel_traversal_cost = a.load_integer("traversal_cost", accel_traversal_cost);
        accel_empty_bonus = a.load_float("empty_bonus", accel_empty_bonus);
        accel_max_prims = a.load_integer("max_prims", accel_max_prims);
        accel_max_depth = a.load_integer("max_depth", accel_max_depth);
        accel_use_memo = a.load_bool("use_memo", accel_use_memo);
        accel_aabb_prefilter = a.load_bool("aabb_prefilter", accel_aabb_prefilter);
    }
    get_default_logger().info(
        "[render_cpu] accel params: isect_cost={} traversal_cost={} empty_bonus={:.2f} max_prims={} max_depth={} "
        "use_memo={} aabb_prefilter={}",
        accel_isect_cost, accel_traversal_cost, accel_empty_bonus, accel_max_prims, accel_max_depth,
        accel_use_memo ? "true" : "false", accel_aabb_prefilter ? "true" : "false");
    auto build_accel_start = std::chrono::steady_clock::now();
    scene.scene = scene_asset;
    scene.build_accel(accel_isect_cost, accel_traversal_cost, accel_empty_bonus, accel_max_prims, accel_max_depth,
                       accel_use_memo, accel_aabb_prefilter);
    AABB3 bound = scene.accel->total_bound;
    auto build_accel_end = std::chrono::steady_clock::now();
    get_default_logger().info("[render_cpu] Accel building took {:.1f} seconds",
                              std::chrono::duration<float>(build_accel_end - build_accel_start).count());
    get_default_logger().info("Scene bound: ({:.3f}, {:.3f}, {:.3f}) -> ({:.3f}, {:.3f}, {:.3f})", bound.min.x(),
                              bound.min.y(), bound.min.z(), bound.max.x(), bound.max.y(), bound.max.z());

    LightPointers light_ptrs;
    // First Gaussian lights / self emission
    for (const auto &l : scene_asset->lights) {
        light_ptrs.lights.push_back(&l);
    }
    std::unique_ptr<SkyLight> sky;
    if (args.contains("sky")) {
        sky = create_sky_light(args["sky"]);
        light_ptrs.lights.push_back(sky.get());
    }
    std::vector<std::unique_ptr<Light>> lights;
    if (args.contains("light")) {
        int n_lights = args["light"].array_size();
        lights.resize(n_lights);
        for (int i = 0; i < n_lights; ++i) {
            lights[i] = create_light(args["light"][i]);
            light_ptrs.lights.push_back(lights[i].get());
        }
    }

    std::unique_ptr<MaterialEditer> material_editor;
    if (args.contains("material_editor")) {
        material_editor = create_material_editor(args["material_editor"]);
    }

    scene.material_editor = material_editor.get();

    CPURendererInput in;
    in.scene = &scene;
    in.naive_sample_free_flight = args.load_bool("naive_sample_free_flight", false);
    get_default_logger().info("[render_cpu] naive free flight sampling: {}",
                              in.naive_sample_free_flight ? "true" : "false");

    std::unique_ptr<LightSampler> light_sampler = std::make_unique<PowerLightSampler>(bound);
    light_sampler->build(light_ptrs);
    in.light_sampler = light_sampler.get();

    if (args.contains("backdrop")) {
        in.backdrop = args.load_vec3("backdrop").array();
        in.include_background = false;
    } else {
        in.include_background = true;
    }
    in.bounces = args.load_integer("bounces");
    in.clamp_indirect = args.load_float("clamp_indirect", 10.0f);
    in.render_width = args.load_integer("render_width");
    in.render_height = args.load_integer("render_height");
    in.bounce_offset = args.load_float("bounce_offset", 0.0f);
    in.point_light_nee = args.load_bool("point_light_nee", true);
    in.rng_seed = args.load_integer("rng_seed", 0);
    in.ignore_light_occlusion = args.load_bool("ignore_light_occlusion", false);
    bool denoise = args.load_bool("denoise", false);
    // The OptiX denoiser needs an albedo guide layer.
    in.output_albedo = denoise;

    in.crop_start_x = args.load_integer("crop_start_x", 0);
    in.crop_start_y = args.load_integer("crop_start_y", 0);
    in.crop_width = args.load_integer("crop_width", 0);
    in.crop_height = args.load_integer("crop_height", 0);
    in.spp = args.load_integer("spp");
    in.spp_prog_interval = args.load_integer("spp_prog_interval", 32);

    const CameraAnimation *camera_anim = nullptr;
    std::unique_ptr<Camera> camera_static;
    std::vector<Camera> batch_cameras;
    std::vector<std::string> batch_names;
    bool batch_mode = false;
    uint32_t n_frames = 0;
    uint32_t frame_offset = 0;
    uint32_t frame_count = 0;
    if (args.contains("camera_transforms")) {
        // Batch mode: render every camera in a NeRF-style transforms_*.json.
        batch_mode = true;
        fs::path transforms_path = args.load_path("camera_transforms");
        float aspect = (float)in.render_width / (float)in.render_height;
        if (!load_batch_cameras(transforms_path, aspect, batch_cameras, batch_names)) {
            get_default_logger().critical("[render_cpu] could not load camera_transforms: {}",
                                          transforms_path.string());
            std::exit(1);
        }
        n_frames = (uint32_t)batch_cameras.size();
        get_default_logger().info("[render_cpu] batch mode: {} cameras from {}", n_frames, transforms_path.string());
    } else if (args.contains("camera_animation")) {
        camera_anim = args.asset_table().get<CameraAnimation>(args.load_string("camera_animation"));
        n_frames = camera_anim->n_frames();
        frame_offset = (uint32_t)args.load_integer("camera_animation_offset", 0);
        frame_count = (uint32_t)args.load_integer("camera_animation_count", 0);
    } else {
        camera_static = create_camera(args["camera"]);
        n_frames = 1;
    }

    std::unique_ptr<PixelFilter> pixel_filter;
    if (args.contains("pixel_filter")) {
        pixel_filter = create_pixel_filter(args["pixel_filter"]);
    } else {
        pixel_filter = std::make_unique<BoxPixelFilter>();
    }
    in.pixel_filter = pixel_filter.get();

    std::unique_ptr<ToneMapper> tone_mapper;
    if (args.contains("tone_mapper")) {
        tone_mapper = create_tone_mapper(args["tone_mapper"]);
    }

    std::unique_ptr<CPURendererBase> renderer;
    if (args.load_bool("exp_render", false)) {
        renderer = std::make_unique<CPURendererExponential>();
    } else {
        renderer = std::make_unique<CPURenderer>();
    }

    std::unique_ptr<OfflineDenoiser> denoiser;
    if (denoise) {
        denoiser = std::make_unique<OfflineDenoiser>();
        if (!denoiser->init((uint32_t)in.render_width, (uint32_t)in.render_height, /*guide_albedo*/ true)) {
            get_default_logger().error("[render_cpu] OptiX denoiser init failed; skipping denoise.");
            denoiser.reset();
        }
    }

    uint32_t frame_start = frame_offset;
    uint32_t frame_end = frame_count == 0 ? n_frames : frame_offset + frame_count;
    for (uint32_t frame_idx = frame_start; frame_idx < frame_end; ++frame_idx) {
        Camera camera_frame;
        if (batch_mode) {
            camera_frame = batch_cameras[frame_idx];
        } else if (camera_anim) {
            float anim_time = camera_anim->duration() * (frame_idx + 0.5f) / (float)n_frames;
            camera_frame = camera_anim->eval(anim_time);
        } else {
            camera_frame = *camera_static;
        }
        in.camera = &camera_frame;

        auto render_start = std::chrono::steady_clock::now();

        auto interval_render_start = render_start;

        in.prog_interval_callback = [&](const RenderTarget2 &rt, int spp_finished) {
            if (batch_mode) {
                // One PNG per view, named after the dataset frame, on the final
                // spp interval. With `denoise` enabled the image is OptiX-denoised
                // before sRGB encoding (denoiser is null otherwise).
                if (spp_finished == in.spp) {
                    save_batch_png(rt, denoiser.get(), task_dir / batch_names[frame_idx]);
                }
                return;
            }
            fs::path save_path_prefix = task_dir / string_format("render_cpu_spp%d", spp_finished);
            std::string save_path_postfix = camera_anim ? string_format("%06u", frame_idx) : std::string();
            rt.composite_and_save_to_exr(save_path_prefix, save_path_postfix);
            if (tone_mapper) {
                rt.composite_and_save_to_png(save_path_prefix, save_path_postfix, tone_mapper.get());
            }

            // OptiX denoise the final image (last SPP interval) only.
            if (denoiser && spp_finished == in.spp) {
                uint32_t n = rt.width * rt.height;
                std::vector<float> color_f4(n * 4), albedo_f4(n * 4), denoised_f4(n * 4);
                rt.composite_main_to_float4(color_f4.data());
                bool has_albedo = rt.composite_aov3_to_float4("albedo", albedo_f4.data());
                if (denoiser->denoise(color_f4.data(), has_albedo ? albedo_f4.data() : nullptr, denoised_f4.data())) {
                    std::vector<color3> rgb(n);
                    std::vector<uint8_t> png;
                    if (tone_mapper) {
                        png.resize(n * 3);
                    }
                    for (uint32_t i = 0; i < n; ++i) {
                        rgb[i][0] = denoised_f4[4 * i + 0];
                        rgb[i][1] = denoised_f4[4 * i + 1];
                        rgb[i][2] = denoised_f4[4 * i + 2];
                        if (tone_mapper) {
                            color3 tm_rgb = (*tone_mapper)(rgb[i]);
                            png[3 * i + 0] =
                                (uint8_t)std::clamp(std::floor(linear_to_srgb(tm_rgb[0]) * 255.0f), 0.0f, 255.0f);
                            png[3 * i + 1] =
                                (uint8_t)std::clamp(std::floor(linear_to_srgb(tm_rgb[1]) * 255.0f), 0.0f, 255.0f);
                            png[3 * i + 2] =
                                (uint8_t)std::clamp(std::floor(linear_to_srgb(tm_rgb[2]) * 255.0f), 0.0f, 255.0f);
                        }
                    }
                    fs::path dn_path = task_dir / string_format("render_cpu_spp%d_denoised", spp_finished);
                    dn_path += save_path_postfix.empty() ? std::string(".exr")
                                                         : string_format("_%s.exr", save_path_postfix.c_str());
                    ks::save_to_exr(reinterpret_cast<const std::byte *>(rgb.data()), /*half*/ false, rt.width,
                                    rt.height, 3, dn_path);
                    get_default_logger().info("[render_cpu] saved denoised image: {}", dn_path.string());
                    if (tone_mapper) {
                        fs::path dn_tonemapped_path =
                            task_dir / string_format("render_cpu_spp%d_denoised", spp_finished);
                        dn_tonemapped_path += save_path_postfix.empty()
                                                  ? std::string(".png")
                                                  : string_format("_%s.png", save_path_postfix.c_str());
                        ks::save_to_png((const std::byte *)png.data(), rt.width, rt.height, 3, dn_tonemapped_path);
                    }

                } else {
                    get_default_logger().error("[render_cpu] denoise failed");
                }
            }

            auto interval_render_end = std::chrono::steady_clock::now();
            get_default_logger().info(
                "[render_cpu] [{}/{}] spp interval took {:.2f} seconds", spp_finished, in.spp,
                std::chrono::duration<float>(interval_render_end - interval_render_start).count());

            interval_render_start = interval_render_end;
        };

        decode_stats_reset();
        render_profile_reset();
        renderer->run(in);

        auto render_end = std::chrono::steady_clock::now();
        get_default_logger().info("[render_cpu] Frame [{}/{}] took {:.2f} seconds", frame_idx, n_frames,
                                  std::chrono::duration<float>(render_end - render_start).count());
        decode_stats_report("render_cpu");
        render_profile_report("render_cpu");
    }

    if (need_delete_scene_asset) {
        delete scene_asset;
    }
}

#pragma once
#include "ks/light.h"
#include "ks/normal_map.h"
#include "ks/principled_bsdf.h"
#include "ks/rng.h"
#include "sggx.h"
#include <memory>
#include <string_view>

struct GaussianMaterial
{
    GaussianMaterial() = default;
    GaussianMaterial(const SGGX &sggx, const ks::PrincipledBSDF::Closure &closure);

    ks::color3 eval(ks::vec3 wo, ks::vec3 wi, ks::RNG &rng) const;
    ks::color3 eval_simple(ks::vec3 wo, ks::vec3 wi, ks::RNG &rng) const;
    ks::color3 eval_diffuse(ks::vec3 wo, ks::vec3 wi, std::pair<ks::vec3, float> Dvis_strat, ks::RNG &rng) const;
    float mis_Dvis_dot(ks::vec3 wo, ks::vec3 wi, std::pair<ks::vec3, float> Dvis_strat, ks::RNG &rng) const;
    ks::color3 eval_specular(ks::vec3 wo, ks::vec3 wi, std::pair<ks::vec3, float> Dvis_strat, ks::RNG &rng) const;

    ks::color3 sample(ks::vec3 wo, ks::vec3 &wi, ks::vec2 u_wm, float u_lobe, ks::vec2 u_wi) const;
    float mis_pdf(ks::vec3 wo, ks::vec3 wi) const;
    float reciprocal_pdf_diffuse(ks::vec3 wo, ks::vec3 wi, ks::RNG &rng) const;

    void set_delta_ndf(const ks::vec3 &n)
    {
        sggx.S_xx = n.x();
        sggx.S_xy = n.y();
        sggx.S_yy = n.z();

        sggx.S_xz = 0.0f;
        sggx.S_yz = 0.0f;
        sggx.S_zz = 0.0f;
    }

    std::optional<ks::vec3> delta_ndf() const
    {
        if (sggx.S_xz == 0.0f && sggx.S_yz == 0.0f && sggx.S_zz == 0.0f) {
            return ks::vec3(sggx.S_xx, sggx.S_xy, sggx.S_yy);
        } else
            return {};
    }

    SGGX sggx;
    ks::mat3 sggx_eigen_vectors; // columns
    ks::vec3 sggx_sigma2;
    ks::PrincipledBSDF::Closure closure;

    int light_index = -1;
};

// struct GaussianMaterial2
//{
//     SGGX sggx;
//     SGGXEllipsoid sggx_ellipsoid;
//     ks::color3 color_r0;
//     ks::color3 color_diffuse_r;
// };

// Heitz, Eric. "Analytical calculation of the solid angle subtended by an arbitrarily positioned ellipsoid to a point
// source." Nuclear Instruments and Methods in Physics Research Section A: Accelerators, Spectrometers, Detectors and
// Associated Equipment 852 (2017): 10-14.

// TODO: possible solid angle sampling and even projected solid angle sampling?:

// Guillen, Ibon, et al. "Area-preserving parameterizations for spherical ellipses." Computer Graphics Forum. Vol. 36.
// No. 4. 2017.
// https://github.com/iguillens/mitsuba-disk-sampling
// Peters, Christoph, and Carsten Dachsbacher. "Sampling projected spherical caps in real time." Proceedings of the ACM
// on Computer Graphics and Interactive Techniques 2.1 (2019): 1-16.

struct GaussianLight final : public ks::Light
{
    GaussianLight() = default;
    GaussianLight(ks::vec3 mu, const ks::quat rotation, ks::vec3 scale, ks::color3 Le, uint32_t prim_id);

    bool delta_position() const { return false; };
    bool delta_direction() const { return false; };

    // NOTE: the point passed in is the shading point
    // NOTE: return throughput weight: (L / pdf)
    ks::color3 sample(const ks::vec3 &p_shade, const ks::vec2 &u, ks::vec3 &wi, float &wi_dist, float &pdf) const final;
    float pdf(const ks::vec3 &p_shade, const ks::vec3 &wi, float wi_dist) const final;
    ks::color3 power(const ks::AABB3 &scene_bound) const;

    ks::vec3 mu;
    ks::mat3 M;
    ks::mat3 Minv;
    ks::mat3 L;
    ks::mat3 RSinv;
    float surface_area;
    ks::color3 Le;

    uint32_t prim_id;
};

inline ks::PrincipledBSDF::Closure scale_add(ks::PrincipledBSDF::Closure c1, ks::PrincipledBSDF::Closure c2,
                                             float scale)
{
    c1.basecolor += c2.basecolor * scale;
    c1.roughness += c2.roughness * scale;
    c1.ax += c2.ax * scale;
    c1.ay += c2.ay * scale;
    c1.metallic += c2.metallic * scale;
    c1.ior += c2.ior * scale;
    c1.specular_r0_mul += c2.specular_r0_mul * scale;
    c1.specular_trans += c2.specular_trans * scale;
    c1.diffuse_trans += c2.diffuse_trans * scale;
    c1.diffuse_trans_fwd += c2.diffuse_trans_fwd * scale;
    c1.emissive += c2.emissive * scale;
    return c1;
}

inline ks::PrincipledBSDF::Closure zero_closure()
{
    ks::PrincipledBSDF::Closure closure;
    closure.basecolor = 0.0f;
    closure.roughness = 0.0f;
    closure.ax = 0.0f;
    closure.ay = 0.0f;
    closure.metallic = 0.0f;
    closure.ior = 0.0f;
    closure.specular_r0_mul = 0.0f;
    closure.specular_trans = 0.0f;
    closure.diffuse_trans = 0.0f;
    closure.diffuse_trans_fwd = 0.0f;
    closure.emissive = 0.0f;
    closure.microfacet = &ks::ggx_adapter;
    return closure;
}

struct Gaussian;

struct MaterialEditer
{
    virtual ~MaterialEditer() = default;
    virtual void edit(ks::vec3 hit_pos, ks::vec3 view_dir, const Gaussian &prim, GaussianMaterial &mat) const = 0;
};

struct GeneralizedTriplanarProjection : public MaterialEditer
{
    GeneralizedTriplanarProjection() = default;
    GeneralizedTriplanarProjection(const ks::PrincipledBSDF *bsdf, const ks::NormalMap *normal_map,
                                   float blend_sharpness, ks::vec3 axis_scale)
        : bsdf(bsdf), normal_map(normal_map), blend_sharpness(blend_sharpness), axis_scale(axis_scale)
    {}

    void edit(ks::vec3 hit_pos, ks::vec3 view_dir, const Gaussian &prim, GaussianMaterial &mat) const final;

    const ks::PrincipledBSDF *bsdf = nullptr;
    const ks::NormalMap *normal_map = nullptr;
    float blend_sharpness;
    ks::vec3 axis_scale;
};

// Creates the material editor described by a `material_editor` config table. "triplanar" is built in; other
// types are added with register_material_editor(), for example from register_extra_assets() (tasks.h).
std::unique_ptr<MaterialEditer> create_material_editor(const ks::ConfigArgs &args);

using MaterialEditorFactory = std::unique_ptr<MaterialEditer> (*)(const ks::ConfigArgs &args);
void register_material_editor(std::string_view type, MaterialEditorFactory factory);
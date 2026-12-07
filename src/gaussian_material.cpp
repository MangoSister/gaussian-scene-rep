#include "gaussian_material.h"
#include "gaussian.h"
#include "ks/assertion.h"
#include "ks/camera.h"
#include "ks/config.h"
#include "ks/file_util.h"
#include "ks/hash.h"
#include "ks/log_util.h"
#include "ks/nee.h"
#include "ks/parallel.h"
#include "ks/render_target.h"
#include "ks/texture.h"
#include <Eigen/Eigenvalues>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using namespace ks;

GaussianMaterial::GaussianMaterial(const SGGX &sggx, const ks::PrincipledBSDF::Closure &closure)
    : sggx(sggx), closure(closure)
{
    if (!delta_ndf()) {
        Eigen::SelfAdjointEigenSolver<mat3> es;
        // https://eigen.tuxfamily.org/dox/classEigen_1_1SelfAdjointEigenSolver.html
        // SelfAdjointEigenSolver::computeDirect has closed-form solution for mat3.
        // double lambda = es.eigenvalues()[0];
        // cout << "Consider the first eigenvalue, lambda = " << lambda << endl;
        // VectorXd v = es.eigenvectors().col(0);
        // cout << "If v is the corresponding eigenvector, then lambda * v = " << endl << lambda * v << endl;
        // cout << "... and A * v = " << endl << A * v << endl << endl;
        es.computeDirect(sggx.to_matrix());
        // Note that the SGGX matrix and its covariance matrix have the same eigenvectors but are not equal in general.
        // aka they have different eigenvalues (sigmas)
        sggx_eigen_vectors = es.eigenvectors(); // columns
        sggx_sigma2 = es.eigenvalues();
    }
}

color3 GaussianMaterial::eval(vec3 wo, vec3 wi, RNG &rng) const
{
    GSR_PROFILE_SCOPE(PS_MATERIAL_EVAL);
    // Very simple MIS compensation (turn off MIS when sggx is close to delta).
    constexpr float mis_stoc_eval_threshold = 0.0f;
    if (auto n = delta_ndf(); n) {
        vec3 wm = *n;
        if (wo.dot(wm) < 0.0f) {
            wm = -wm;
        }
        Frame sh_frame(wm);
        vec3 wo_local = sh_frame.to_local(wo);
        vec3 wi_local = sh_frame.to_local(wi);
        return PrincipledBSDF::internal::eval(wo_local, wi_local, closure);
    } else if (sggx.to_matrix().determinant() < mis_stoc_eval_threshold) {
        vec3 wm = sggx.sample_Dvis(wo, rng.next2d());
        Frame sh_frame(wm);
        vec3 wo_local = sh_frame.to_local(wo);
        vec3 wi_local = sh_frame.to_local(wi);
        return PrincipledBSDF::internal::eval(wo_local, wi_local, closure);
    } else {
        // TODO: optimize as a lot of terms cancel each other out.
        vec3 wm = sggx.sample_Dvis(wo, rng.next2d());
        float pdf_Dvis = sggx.eval_Dvis(wo, wm);
        std::pair<vec3, float> Dvis_strat = {wm, pdf_Dvis};
        return eval_diffuse(wo, wi, Dvis_strat, rng) + eval_specular(wo, wi, Dvis_strat, rng);
    }
}

color3 GaussianMaterial::eval_simple(vec3 wo, vec3 wi, RNG &rng) const
{
    vec3 wm;
    if (auto n = delta_ndf(); n) {
        wm = *n;
        if (wo.dot(wm) < 0.0f) {
            wm = -wm;
        }
    } else {
        wm = sggx.sample_Dvis(wo, rng.next2d());
    }

    Frame sh_frame(wm);
    vec3 wo_local = sh_frame.to_local(wo);
    vec3 wi_local = sh_frame.to_local(wi);
    return PrincipledBSDF::internal::eval(wo_local, wi_local, closure);
}

color3 GaussianMaterial::eval_diffuse(vec3 wo, vec3 wi, std::pair<vec3, float> Dvis_strat, RNG &rng) const
{
    float lobe_weight = (1.0f - closure.metallic) * (1.0f - closure.specular_trans);
    if (lobe_weight == 0.0f) {
        return color3::Zero();
    }

    return lobe_weight * closure.basecolor * mis_Dvis_dot(wo, wi, Dvis_strat, rng);
}

float GaussianMaterial::mis_Dvis_dot(vec3 wo, vec3 wi, std::pair<vec3, float> Dvis_strat, RNG &rng) const
{
    float est = 0.0f;
    {
        auto [wm_Dvis, pdf_Dvis] = Dvis_strat;
        if (pdf_Dvis > 0.0f) {
            float est_Dvis = saturate(wm_Dvis.dot(wi));
            float pdf_cosine = saturate(wm_Dvis.dot(wi)) * inv_pi;
            est += inv_pi * est_Dvis * power_heur<1>(pdf_Dvis, pdf_cosine);
        }
    }
    {
        vec3 wm_cosine = sample_cosine_hemisphere(rng.next2d(), wi);
        float est_cosine = sggx.eval_Dvis(wo, wm_cosine);
        float pdf_cosine = saturate(wm_cosine.dot(wi)) * inv_pi;
        float pdf_Dvis = est_cosine;
        est += est_cosine * power_heur<1>(pdf_cosine, pdf_Dvis);
    }
    return est;
}

color3 GaussianMaterial::eval_specular(vec3 wo, vec3 wi, std::pair<vec3, float> Dvis_strat, RNG &rng) const
{
    color3 est = color3::Zero();
    {
        auto [wm_Dvis, pdf_Dvis] = Dvis_strat;
        Frame sh_frame(wm_Dvis);
        vec3 wo_local = sh_frame.to_local(wo);
        vec3 wi_local = sh_frame.to_local(wi);
        if (wo_local.z() > 0.0f && wi_local.z() > 0.0f) {
            color3 est_Dvis = PrincipledBSDF::internal::eval_metallic_specular(wo_local, wi_local, closure) +
                              PrincipledBSDF::internal::eval_dielectric_specular(wo_local, wi_local, closure);

            if (!est_Dvis.isZero() && pdf_Dvis > 0.0f) {
                vec3 wh = (wo + wi).normalized();
                vec3 X, Y;
                orthonormal_basis(wh, X, Y);
                vec3 wm(X.dot(wm_Dvis), Y.dot(wm_Dvis), wh.dot(wm_Dvis));
                float pdf_Dmicro = closure.microfacet->pdf(closure.ax, closure.ay, wm);
                est += est_Dvis * power_heur<1>(pdf_Dvis, pdf_Dmicro);
            }
        }
    }
    {
        vec3 wh = (wo + wi).normalized();
        vec3 wm = closure.microfacet->sample(closure.ax, closure.ay, rng.next2d());
        float pdf_Dmicro = closure.microfacet->pdf(closure.ax, closure.ay, wm);
        vec3 X, Y;
        orthonormal_basis(wh, X, Y);
        wm = X * wm.x() + Y * wm.y() + wh * wm.z();
        Frame sh_frame(wm);
        vec3 wo_local = sh_frame.to_local(wo);
        vec3 wi_local = sh_frame.to_local(wi);
        if (wo_local.z() > 0.0f && wi_local.z() > 0.0f) {
            color3 est_Dmicro = sggx.eval_Dvis(wo, wm) *
                                (PrincipledBSDF::internal::eval_metallic_specular(wo_local, wi_local, closure) +
                                 PrincipledBSDF::internal::eval_dielectric_specular(wo_local, wi_local, closure)) /
                                pdf_Dmicro;
            if (!est_Dmicro.isZero()) {
                float pdf_Dvis = sggx.eval_Dvis(wo, wm);
                est += est_Dmicro * power_heur<1>(pdf_Dmicro, pdf_Dvis);
            }
        }
    }
    return est;
}

color3 GaussianMaterial::sample(ks::vec3 wo, ks::vec3 &wi, ks::vec2 u_wm, float u_lobe, ks::vec2 u_wi) const
{
    GSR_PROFILE_SCOPE(PS_MATERIAL_SAMPLE);
    vec3 wm;
    if (auto n = delta_ndf(); n) {
        wm = *n;
        if (wo.dot(wm) < 0.0f) {
            wm = -wm;
        }
    } else {
        wm = sggx.sample_Dvis(wo, u_wm);
    }

    Frame sh_frame(wm);
    vec3 wo_local = sh_frame.to_local(wo);

    vec3 wi_local;
    float pdf;
    color3 sample_weight = PrincipledBSDF::internal::sample(wo_local, wi_local, closure, u_lobe, u_wi, pdf);
    wi = sh_frame.to_world(wi_local);

    return sample_weight;
}

float GaussianMaterial::mis_pdf(vec3 wo, vec3 wi) const
{
    if (auto n = delta_ndf(); n) {
        vec3 wm = *n;
        if (wo.dot(wm) < 0.0f) {
            wm = -wm;
        }
        Frame sh_frame(wm);
        vec3 wo_local = sh_frame.to_local(wo);
        vec3 wi_local = sh_frame.to_local(wi);
        return PrincipledBSDF::internal::pdf(wo_local, wi_local, closure);
    }
    // vec3 wm = sggx.sample_Dvis(wo, rng.next2d());
    // float pdf_Dvis = sggx.eval_Dvis(wo, wm);
    // std::pair<vec3, float> Dvis_strat = {wm, pdf_Dvis};
    // float pdf_diffuse = mis_Dvis_dot(wo, wi, Dvis_strat, rng);
    vec3 wh = (wo + wi).normalized();
    float pdf_diffuse = inv_pi * saturate(wh.dot(wo));

    int max_index;
    float max_sigma2 = sggx_sigma2.maxCoeff(&max_index);
    vec3 roughen_sigma2;
    roughen_sigma2[max_index] = max_sigma2;
    for (int i = 1; i < 3; ++i) {
        roughen_sigma2[(max_index + i) % 3] =
            std::min(max_sigma2, sggx_sigma2[(max_index + i) % 3] + max_sigma2 * closure.ax * closure.ay);
    }
    mat3 S_roughen = sggx_eigen_vectors * roughen_sigma2.asDiagonal() * sggx_eigen_vectors.transpose();
    SGGX sggx_roughen(S_roughen);

    // vec3 wh = (wo + wi).normalized();
    float pdf_specular = sggx_roughen.eval_Dvis(wo, wh);

    // TODO:
    float weight_diffuse = (1.0f - closure.metallic) * luminance(closure.basecolor) * inv_pi;
    float weight_specular = 1.0f;

    return (weight_specular * pdf_specular + weight_diffuse * pdf_diffuse) / (weight_specular + weight_diffuse);
}

float GaussianMaterial::reciprocal_pdf_diffuse(vec3 wo, vec3 wi, RNG &rng) const
{
    float series = 1.0f;
    float a_prod = 1.0f;
    while (true) {
        vec3 wm = sggx.sample_Dvis(wo, rng.next2d());
        float pdf_Dvis = sggx.eval_Dvis(wo, wm);
        std::pair<vec3, float> Dvis_strat = {wm, pdf_Dvis};
        float a = 1.0f - mis_Dvis_dot(wo, wi, Dvis_strat, rng);
        a_prod *= a;

        constexpr float rr_threshold = 0.25f;
        if (a_prod < rr_threshold) {
            float q = a_prod / rr_threshold;
            if (rng.next() < q) {
                // survive
                a_prod /= (1.0f - q);
                series += a_prod;
            } else {
                // terminate
                break;
            }
        }
    }
    float H = (1.0f - closure.metallic) * (1.0f - closure.specular_trans) * luminance(closure.basecolor) * inv_pi;
    return series / H;
}

GaussianLight::GaussianLight(ks::vec3 mu, const ks::quat rotation, ks::vec3 scale, color3 Le, uint32_t prim_id)
    : mu(mu), Le(Le), prim_id(prim_id)
{
    ASSERT(!Le.cwiseMax(0.0f).isZero());
    scale /= Gaussian::bounding_ellipsoid_scale;

    ks::mat3 R = rotation.toRotationMatrix();
    ks::mat3 S = ks::mat3::Identity();
    S(0, 0) = scale.x();
    S(1, 1) = scale.y();
    S(2, 2) = scale.z();
    ks::mat3 Sinv = ks::mat3::Identity();
    Sinv(0, 0) = 1.0f / S(0, 0);
    Sinv(1, 1) = 1.0f / S(1, 1);
    Sinv(2, 2) = 1.0f / S(2, 2);
    M = R * S * R.transpose();
    Minv = R * Sinv * R.transpose();

    RSinv = Sinv * R.transpose(); // Avoid a generic inverse

    mat3 RS = R * S;
    L = (RS * RS.transpose()).llt().matrixL();

    // there is no easy formula for ellipsoid surface area...
    // https://en.wikipedia.org/wiki/Ellipsoid#Surface_area
    constexpr float p = 1.6075f;
    surface_area = 4.0f * pi *
                   std::pow((std::pow(scale.x() * scale.y(), p) + std::pow(scale.x() * scale.z(), p) +
                             std::pow(scale.y() * scale.z(), p)) /
                                3.0f,
                            1.0f / p);
}

// Corresponding to origin
static std::tuple<bool, vec3, vec3, vec3, float, float> ellipsoid_to_ellipse(vec3 mu, const mat3 &M, const mat3 &Minv)
{
    // ellipsoid to sphere
    vec3 pb = Minv * mu;

    // sphere to disk
    float theta = std::asin(std::clamp(1.0f / pb.norm(), -1.0f, 1.0f));
    theta = std::clamp(theta, -0.5f * pi, 0.5f * pi);
    vec3 pc = sqr(std::cos(theta)) * pb;
    float pc_norm = pc.norm();
    if (pc_norm == 0.0f) {
        return {false, vec3(), vec3(), vec3(), 0.0f, 0.0f};
    }
    float radius = std::tan(theta) * pc_norm;
    vec3 C1, C2;
    orthonormal_basis(pc / pc_norm, C1, C2);

    // disk to ellipse
    vec3 pd = M * pc;
    vec3 D1_ = M * radius * C1;
    vec3 D2_ = M * radius * C2;

    // ellipse principal axes
    mat2 Q;
    Q(0, 0) = D1_.dot(D1_);
    Q(0, 1) = Q(1, 0) = D1_.dot(D2_);
    Q(1, 1) = D2_.dot(D2_);
    Eigen::SelfAdjointEigenSolver<mat2> es;
    es.computeDirect(Q);
    mat2 eigenvectors = es.eigenvectors(); // columns
    vec2 eigenvalues = es.eigenvalues();

    vec3 D1 = eigenvectors(0, 0) * D1_ + eigenvectors(1, 0) * D2_;
    D1.normalize();
    vec3 D2 = eigenvectors(0, 1) * D1_ + eigenvectors(1, 1) * D2_;
    D2.normalize();

    float d1 = std::sqrt(eigenvalues[0]);
    float d2 = std::sqrt(eigenvalues[1]);
    // if (!(D1.allFinite() && D2.allFinite() && std::isfinite(d1) && d1 > 0.0f && std::isfinite(d2) && d2 > 0.0f)) {
    //     printf("(%f, %f, %f), (%f, %f, %f, %f, %f, %f, %f, %f, %f), (%f, %f, %f, %f, %f, %f, %f, %f, %f)\n", mu.x(),
    //            mu.y(), mu.z(), M(0, 0), M(0, 1), M(0, 2), M(1, 0), M(1, 1), M(1, 2), M(2, 0), M(2, 1), M(2, 2),
    //            Minv(0, 0), Minv(0, 1), Minv(0, 2), Minv(1, 0), Minv(1, 1), Minv(1, 2), Minv(2, 0), Minv(2, 1),
    //            Minv(2, 2));
    // }
    ASSERT(D1.allFinite() && D2.allFinite() && std::isfinite(d1) && d1 > 0.0f && std::isfinite(d2) && d2 > 0.0f);
    return {true, pd, D1, D2, d1, d2};
}

// NOTE: return throughput weight: (L / pdf)
color3 GaussianLight::sample(const vec3 &p_shade, const vec2 &u, vec3 &wi, float &wi_dist, float &pdf) const
{
    vec3 p_shade_local = RSinv * (p_shade - mu);
    vec3 p;
    vec3 n;
    if (p_shade_local.squaredNorm() <= 1.0f) {
        vec3 p_sph;
        p = sample_uniform_ellipsoid(L, mu, u, &p_sph);
        pdf = 1.0f / surface_area;
        n = (RSinv.transpose() * RSinv * p_sph).normalized();
    } else {
        // Convert to disk corresponding to p_shade
        auto [succ, pd, D1, D2, d1, d2] = ellipsoid_to_ellipse(mu - p_shade, M, Minv);
        if (!succ) {
            wi_dist = 0.0f;
            pdf = 0.0f;
            return color3::Zero();
        }
        vec2 p_disk_local = sample_disk(u);
        p = p_disk_local.x() * d1 * D1 + p_disk_local.y() * d2 * D2 + pd + p_shade;

        pdf = 1.0f / (pi * d1 * d2);
        n = D1.cross(D2);
    }

    wi = p - p_shade;
    float wi_dist2 = wi.squaredNorm();
    if (wi_dist2 == 0.0f) {
        wi_dist = 0.0f;
        pdf = 0.0f;
        return color3::Zero();
    }
    wi_dist = std::sqrt(wi_dist2);
    wi /= wi_dist;

    float absdot = std::abs(n.dot(wi));
    if (absdot == 0.0f) {
        wi_dist = 0.0f;
        pdf = 0.0f;
        return color3::Zero();
    }
    pdf *= (wi_dist2 / absdot);

    // Need to push out wi_dist to avoid self occlusion; to be improved
    constexpr float shadow_eps = 1e-2f;
    {
        ks::vec3 Qd = RSinv * wi;
        ks::vec3 Qf = RSinv * (p_shade - mu);

        float a = Qd.dot(Qd);
        float b_ = -Qd.dot(Qf);
        float c = Qf.dot(Qf) - 1.0;

        float t0, t1;
        if (a == 0.0 && b_ == 0.0) {
            goto Done;
        }
        if (a == 0.0) {
            t0 = t1 = 0.5 * c / b_;
            ASSERT(std::isfinite(t0));
            wi_dist = std::max(t0 - shadow_eps, 0.0f);
            goto Done;
        }

        float discrim = 1.0 - (Qf + b_ / a * Qd).squaredNorm();
        if (discrim < 0.0) {
            goto Done;
        }
        float sqrt_ad = std::sqrt(a * discrim);

        float q;
        if (b_ < 0.0) {
            q = b_ - sqrt_ad;
        } else {
            q = b_ + sqrt_ad;
        }
        t0 = q / a;
        t1 = c / q;
        if (t0 > t1)
            std::swap(t0, t1);

        if (t0 > 0.0f) {
            wi_dist = std::max(t0 - shadow_eps, 0.0f);
        } else if (t1 > 0.0f) {
            wi_dist = std::max(t1 - shadow_eps, 0.0f);
        }
    }

Done:
    ASSERT(wi.allFinite() && Le.allFinite() && std::isfinite(pdf) && std::isfinite(wi_dist));
    return Le / pdf;
}

float GaussianLight::pdf(const vec3 &p_shade, const vec3 &wi, float wi_dist) const
{
    // Assume already hit (tested by external intersector)
    float pdf;
    vec3 p_shade_local = RSinv * (p_shade - mu);
    vec3 n;
    if (p_shade_local.squaredNorm() <= 1.0f) {
        pdf = 1.0f / surface_area;
        vec3 p = p_shade + wi * wi_dist;
        vec3 p_sph = RSinv * (p - mu);
        n = (RSinv.transpose() * RSinv * p_sph).normalized();
    } else {
        auto [succ, pd, D1, D2, d1, d2] = ellipsoid_to_ellipse(mu - p_shade, M, Minv);
        if (!succ) {
            return 0.0f;
        }
        pdf = 1.0f / (pi * d1 * d2);
        n = D1.cross(D2);
        // NOTE:
        wi_dist = pd.dot(n) / wi.dot(n);
    }

    float absdot = std::abs(n.dot(wi));
    if (absdot == 0.0f) {
        return 0.0f;
    }
    pdf *= (sqr(wi_dist) / absdot);
    return pdf;
}

color3 GaussianLight::power(const AABB3 &scene_bound) const { return Le * (pi * surface_area); }

//-----------------------------------------------------------------------------
// [Material editing applications]
//-----------------------------------------------------------------------------

//-----------------------------------------------------------------------------
// [generalized triplanar]
//-----------------------------------------------------------------------------

void GeneralizedTriplanarProjection::edit(vec3 hit_pos, vec3 view_dir, const Gaussian &prim,
                                          GaussianMaterial &mat) const
{
    vec3 weight;
    auto n = mat.delta_ndf();
    if (n) {
        vec3 abs_n = (*n).cwiseAbs();
        weight.x() = std::pow(abs_n.x(), blend_sharpness);
        weight.y() = std::pow(abs_n.y(), blend_sharpness);
        weight.z() = std::pow(abs_n.z(), blend_sharpness);

    } else {
        float sigma_x = mat.sggx.sigma(vec3::UnitX());
        float sigma_y = mat.sggx.sigma(vec3::UnitY());
        float sigma_z = mat.sggx.sigma(vec3::UnitZ());
        weight = vec3(sigma_x, sigma_y, sigma_z).normalized();
        weight.x() = std::pow(weight.x(), blend_sharpness);
        weight.y() = std::pow(weight.y(), blend_sharpness);
        weight.z() = std::pow(weight.z(), blend_sharpness);
    }
    weight /= (weight.x() + weight.y() + weight.z());

    hit_pos = hit_pos.cwiseProduct(axis_scale);

    Intersection it_xy;
    it_xy.uv = vec2(hit_pos.x(), hit_pos.y());
    it_xy.dudx = it_xy.dvdx = it_xy.dudy = it_xy.dvdy = 0.0f;

    Intersection it_xz;
    it_xz.uv = vec2(hit_pos.x(), hit_pos.z());
    it_xz.dudx = it_xz.dvdx = it_xz.dudy = it_xz.dvdy = 0.0f;

    Intersection it_yz;
    it_yz.uv = vec2(hit_pos.y(), hit_pos.z());
    it_yz.dudx = it_yz.dvdx = it_yz.dudy = it_yz.dvdy = 0.0f;

    if (bsdf) {
        PrincipledBSDF::Closure c_xy = bsdf->eval_closure(it_xy);
        // c_xy.basecolor = color3(1, 0, 0);
        PrincipledBSDF::Closure c_xz = bsdf->eval_closure(it_xz);
        // c_xz.basecolor = color3(0, 1, 0);
        PrincipledBSDF::Closure c_yz = bsdf->eval_closure(it_yz);
        // c_yz.basecolor = color3(0, 0, 1);
        mat.closure =
            scale_add(scale_add(scale_add(zero_closure(), c_yz, weight.x()), c_xz, weight.y()), c_xy, weight.z());
    }

    if (normal_map) {
        if (n) {
            it_xy.sh_frame = Frame(*n);
            normal_map->apply(it_xy);
            it_xz.sh_frame = Frame(*n);
            normal_map->apply(it_xz);
            it_yz.sh_frame = Frame(*n);
            normal_map->apply(it_yz);

            vec3 n_perturb =
                it_yz.sh_frame.n * weight.x() + it_xz.sh_frame.n * weight.y() + it_xy.sh_frame.n * weight.z();
            n_perturb.normalize();

            SGGX sggx;
            sggx.S_xx = n_perturb.x();
            sggx.S_xy = n_perturb.y();
            sggx.S_yy = n_perturb.z();
            sggx.S_xz = 0.0f;
            sggx.S_yz = 0.0f;
            sggx.S_zz = 0.0f;
            mat.sggx = sggx;
        } else {
            int max_index;
            float max_sigma2 = mat.sggx_sigma2.maxCoeff(&max_index);
            vec3 dominant_eigen_vec = mat.sggx_eigen_vectors.col(max_index);

            it_xy.sh_frame = Frame(dominant_eigen_vec);
            normal_map->apply(it_xy);
            it_xz.sh_frame = Frame(dominant_eigen_vec);
            normal_map->apply(it_xz);
            it_yz.sh_frame = Frame(dominant_eigen_vec);
            normal_map->apply(it_yz);

            vec3 n_perturb =
                it_yz.sh_frame.n * weight.x() + it_xz.sh_frame.n * weight.y() + it_xy.sh_frame.n * weight.z();
            n_perturb.normalize();

            mat3 R = quat::FromTwoVectors(dominant_eigen_vec, n_perturb).toRotationMatrix();
            mat3 S = mat.sggx.to_matrix();
            S = R * S * R.transpose();
            SGGX sggx(S);
            mat = GaussianMaterial(sggx, mat.closure);
        }
    }
}

namespace
{
// Editor types added with register_material_editor(), in registration order.
std::vector<std::pair<std::string, MaterialEditorFactory>> &material_editor_registry()
{
    static std::vector<std::pair<std::string, MaterialEditorFactory>> registry;
    return registry;
}
} // namespace

void register_material_editor(std::string_view type, MaterialEditorFactory factory)
{
    material_editor_registry().emplace_back(std::string(type), factory);
}

std::unique_ptr<MaterialEditer> create_material_editor(const ks::ConfigArgs &args)
{
    std::string type = args.load_string("type");
    if (type == "triplanar") {
        const PrincipledBSDF *edit_bsdf = nullptr;
        if (args.contains("bsdf")) {
            edit_bsdf = dynamic_cast<const PrincipledBSDF *>(args.asset_table().get<BSDF>(args.load_string("bsdf")));
            if (!edit_bsdf) {
                fprintf(stderr, "Only supported principled bsdf for now.\n");
                std::abort();
            }
        }
        const NormalMap *edit_normal_map = nullptr;
        if (args.contains("normal_map")) {
            edit_normal_map = args.asset_table().get<NormalMap>(args.load_string("normal_map"));
        }
        float blend_sharpness = args.load_float("blend_sharpness");
        vec3 axis_scale = args.load_vec3("axis_scale", false, vec3::Ones());
        return std::make_unique<GeneralizedTriplanarProjection>(edit_bsdf, edit_normal_map, blend_sharpness,
                                                                axis_scale);
    }
    for (const auto &[name, factory] : material_editor_registry()) {
        if (type == name) {
            return factory(args);
        }
    }
    std::string known = "triplanar";
    for (const auto &entry : material_editor_registry()) {
        known += ", " + entry.first;
    }
    get_default_logger().critical("[material_editor] Unknown type \"{}\" (known: {}).", type, known);
    std::exit(EXIT_FAILURE);
}
#include "sggx.h"
#include "ks/assertion.h"
#include <Eigen/Eigenvalues>

using namespace ks;

SGGX::SGGX(const vec3 &w, float sigma, bool surface)
{
    vec3 X, Y;
    orthonormal_basis(w, X, Y);
    mat3 B;
    B.col(0) = X;
    B.col(1) = Y;
    B.col(2) = w;
    float sigma2 = sigma * sigma;
    mat3 Sigma = mat3::Zero();
    if (surface) {
        Sigma(0, 0) = sigma2;
        Sigma(1, 1) = sigma2;
        Sigma(2, 2) = 1.0f;
    } else {
        Sigma(0, 0) = 1.0f;
        Sigma(1, 1) = sigma2;
        Sigma(2, 2) = sigma2;
    }
    mat3 S = B * Sigma * B.transpose();
    S_xx = S(0, 0);

    S_xy = S(1, 0);
    S_yy = S(1, 1);

    S_xz = S(2, 0);
    S_yz = S(2, 1);
    S_zz = S(2, 2);
}

float SGGX::eval_D(const vec3 &wm) const
{
    const float detS = to_matrix().determinant();
    // NOTE: the original implementation suffers from catastrophic cancellation when S approaches degeneration...
    // const float detS =
    //     S_xx * S_yy * S_zz - S_xx * S_yz * S_yz - S_yy * S_xz * S_xz - S_zz * S_xy * S_xy + 2.0f * S_xy * S_xz *
    //     S_yz;
    const float den =
        wm.x() * wm.x() * (S_yy * S_zz - S_yz * S_yz) + wm.y() * wm.y() * (S_xx * S_zz - S_xz * S_xz) +
        wm.z() * wm.z() * (S_xx * S_yy - S_xy * S_xy) +
        2.0f * (wm.x() * wm.y() * (S_xz * S_yz - S_zz * S_xy) + wm.x() * wm.z() * (S_xy * S_yz - S_yy * S_xz) +
                wm.y() * wm.z() * (S_xy * S_xz - S_xx * S_yz));

    if (den == 0.0f) {
        // TODO: not great...
        return 0.0f;
    }
    float D = std::pow(std::abs(detS), 1.5f) / (pi * den * den);
    ASSERT(std::isfinite(D));
    return D;
}

float SGGX::eval_Dvis(const vec3 &wi, const vec3 &wm) const { return saturate(wi.dot(wm)) * eval_D(wm) / sigma(wi); }

vec3 SGGX::sample_Dvis(const vec3 &wi, const vec2 &rnd) const
{
    float U1 = rnd[0];
    float U2 = rnd[1];

    // generate sample (u, v, w)
    const float r = std::sqrt(U1);
    const float phi = two_pi * U2;
    const float u = r * std::cos(phi);
    const float v = r * std::sin(phi);
    const float w = std::sqrt(1.0f - u * u - v * v);

    // build orthonormal basis
    vec3 wk, wj;
    orthonormal_basis(wi, wk, wj);

    // project S in this basis
    const float S_kk = wk.x() * wk.x() * S_xx + wk.y() * wk.y() * S_yy + wk.z() * wk.z() * S_zz +
                       2.0f * (wk.x() * wk.y() * S_xy + wk.x() * wk.z() * S_xz + wk.y() * wk.z() * S_yz);
    const float S_jj = wj.x() * wj.x() * S_xx + wj.y() * wj.y() * S_yy + wj.z() * wj.z() * S_zz +
                       2.0f * (wj.x() * wj.y() * S_xy + wj.x() * wj.z() * S_xz + wj.y() * wj.z() * S_yz);
    const float S_ii = wi.x() * wi.x() * S_xx + wi.y() * wi.y() * S_yy + wi.z() * wi.z() * S_zz +
                       2.0f * (wi.x() * wi.y() * S_xy + wi.x() * wi.z() * S_xz + wi.y() * wi.z() * S_yz);
    const float S_kj = wk.x() * wj.x() * S_xx + wk.y() * wj.y() * S_yy + wk.z() * wj.z() * S_zz +
                       (wk.x() * wj.y() + wk.y() * wj.x()) * S_xy + (wk.x() * wj.z() + wk.z() * wj.x()) * S_xz +
                       (wk.y() * wj.z() + wk.z() * wj.y()) * S_yz;
    const float S_ki = wk.x() * wi.x() * S_xx + wk.y() * wi.y() * S_yy + wk.z() * wi.z() * S_zz +
                       (wk.x() * wi.y() + wk.y() * wi.x()) * S_xy + (wk.x() * wi.z() + wk.z() * wi.x()) * S_xz +
                       (wk.y() * wi.z() + wk.z() * wi.y()) * S_yz;
    const float S_ji = wj.x() * wi.x() * S_xx + wj.y() * wi.y() * S_yy + wj.z() * wi.z() * S_zz +
                       (wj.x() * wi.y() + wj.y() * wi.x()) * S_xy + (wj.x() * wi.z() + wj.z() * wi.x()) * S_xz +
                       (wj.y() * wi.z() + wj.z() * wi.y()) * S_yz;

    // compute normal
    float sqrtDetSkji = std::sqrt(std::abs(S_kk * S_jj * S_ii - S_kj * S_kj * S_ii - S_ki * S_ki * S_jj -
                                           S_ji * S_ji * S_kk + 2.0f * S_kj * S_ki * S_ji));
    // clamp the values inside sqrt to avoid numerical errors with delta distribution
    // TODO: this eps is not great either...
    constexpr float eps = 1e-5f;
    float inv_sqrtS_ii = 1.0f / std::sqrt(std::max(S_ii, eps));
    float tmp = std::sqrt(std::max(S_jj * S_ii - S_ji * S_ji, eps));
    vec3 Mk(sqrtDetSkji / tmp, 0.0f, 0.0f);
    vec3 Mj(-inv_sqrtS_ii * (S_ki * S_ji - S_kj * S_ii) / tmp, inv_sqrtS_ii * tmp, 0);
    vec3 Mi(inv_sqrtS_ii * S_ki, inv_sqrtS_ii * S_ji, inv_sqrtS_ii * S_ii);
    vec3 wm_kji = (u * Mk + v * Mj + w * Mi).normalized();
    // DEBUG
    // if (!wm_kji.allFinite()) {
    //    printf("%f | %f | %f | %f | %f | %f| (%f, %f, %f)\n", S_xx, S_yy, S_zz, S_xy, S_xz, S_yz, wi.x(), wi.y(),
    //           wi.z());
    //}
    ASSERT(wm_kji.allFinite());
    // rotate back to world basis
    return wm_kji.x() * wk + wm_kji.y() * wj + wm_kji.z() * wi;
}

float SGGX::sigma(const vec3 &wi) const
{
    const float sigma_squared = wi.x() * wi.x() * S_xx + wi.y() * wi.y() * S_yy + wi.z() * wi.z() * S_zz +
                                2.0f * (wi.x() * wi.y() * S_xy + wi.x() * wi.z() * S_xz + wi.y() * wi.z() * S_yz);
    // TODO: not great...
    return std::sqrt(std::max(sigma_squared, 1e-12f));
}

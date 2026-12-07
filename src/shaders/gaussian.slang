implementing gsr;

import "../ks/gpu/shaders/ks";

static const double sqrt_0_5 = 0.70710678118654752440;
static const double sqrt_2 = 1.41421356237309504880; // Must be double: float is not precise enough here.
static const float sqrt_half_pi = 1.25331413731550025121;
static const float inv_two_pi_3_div_2 = 0.06349363593f; // = 1.0 / std::pow(2.0f * ks::pi, 1.5f)

// exp(-0.5 (x-mu)^T Sigma^-1 (x-mu)) = c   <=>
// (x-mu)^T Sigma^-1 (x-mu) = -2 ln(c)      <=>
// (x-mu)^T ( 1/(-2 ln(c)) * Sigma^-1) (x-mu) = 1 (standard quadric equation) <=>
// (x-mu)^T ( (bounding_ellipsoid_scale * RSinv)^T (bounding_ellipsoid_scale * RSinv) ) (x-mu) = 1
static const float cutoff = 0.01f;
static const float bounding_ellipsoid_scale = sqrt(1.0f / (-2.0f * log(cutoff)));

enum AlphaInterpType
{
    Raw,
    Scale, // Remap from 3DGS. See Appendix A.
};

interface GaussianInterface : IDifferentiable
{
    // What differentiable code reads through a generic G must be a differentiable method: Slang can't
    // differentiate through property requirements. Implementations also keep matching properties.
    [Differentiable]
    float3x3 get_R();
    [Differentiable]
    float3 get_S();
    [Differentiable]
    float3x3 get_Rt();
    [Differentiable]
    float3 get_Sinv();
    [Differentiable]
    float3 get_mu();
    [Differentiable]
    float get_cb_magnitude();

    property float magnitude { get; }
    property AlphaInterpType alpha_type { get; }
}

AABB<3> compute_bound<G>(G g)
    where G : GaussianInterface
{
    // https://tavianator.com/2014/ellipsoid_bounding_boxes.html
    float3x3 R = g.get_R();
    float3x3 S = make_diagonal(g.get_S());
    float3x3 RS = mul(R, S);

    float3 ext = float3(length(RS[0]), length(RS[1]), length(RS[2]));
    ext /= bounding_ellipsoid_scale;
    // We can also calculate the AABB on the fly from RS.
    // But that means we either store RS which is even bigger, or do a matrix inverse on RSinv, which I want to
    // avoid.
    AABB<3> b;

    float3 mu = g.get_mu();
    b.min_value.x = mu.x - ext.x;
    b.max_value.x = mu.x + ext.x;

    b.min_value.y = mu.y - ext.y;
    b.max_value.y = mu.y + ext.y;

    b.min_value.z = mu.z - ext.z;
    b.max_value.z = mu.z + ext.z;
    return b;
}

Optional<float2> intersect_ellipsoid<G>(G g, RayDesc ray)
    where G : GaussianInterface
{
    // Modified from Haines, Eric, Johannes Günther, and Tomas Akenine-Möller. "Precision improvements for
    // ray/sphere intersection." Ray Tracing Gems.
    // We extend the method to ellipsoid. Hopefully it's still robust.
    float3 mu = g.get_mu();
    float3x3 Rt = g.get_Rt();
    float3 Sinv = g.get_Sinv();

    float3 f = ray.Origin - mu;
    float3 d = ray.Direction;

    float3 Qd = Sinv * mul(Rt, (bounding_ellipsoid_scale * d));
    float3 Qf = Sinv * mul(Rt, (bounding_ellipsoid_scale * f));

    float a = dot(Qd, Qd);
    float b_ = -dot(Qd, Qf);
    float c = dot(Qf, Qf) - 1.0;

    float t0, t1;
    if (a == 0.0 && b_ == 0.0) {
        return none;
    }
    if (a == 0.0) {
        t0 = t1 = 0.5 * c / b_;
        // ASSERT(std::isfinite(t0));
        return float2(t0, t0);
    }
    float discrim = 1.0 - length_sqr(Qf + (b_ / a) * Qd);
    if (discrim < 0.0) {
        return none;
    }
    float sqrt_ad = sqrt(a * discrim);

    float q;
    if (b_ < 0.0) {
        q = b_ - sqrt_ad;
    } else {
        q = b_ + sqrt_ad;
    }
    t0 = q / a;
    t1 = c / q;
    if (t0 > t1)
        swap(t0, t1);

    if (ray.TMax < t0 || ray.TMin > t1)
        return none;

    // NOTE: entire ray inside also counts as true.
    // if (ray.tmin > t0 && ray.tmax < t1)
    //    return false;
    // ASSERT(std::isfinite(t0));
    return float2(max(t0, ray.TMin), min(t1, ray.TMax));
}

[Differentiable]
float view_scale_factor<G>(G g, float3 dir)
    where G : GaussianInterface
{
    dir = normalize(dir);
    float3 x_vec, y_vec;
    orthonormal_basis(dir, x_vec, y_vec);

    float3x3 cur_Rt;
    cur_Rt[0] = x_vec;
    cur_Rt[1] = y_vec;
    cur_Rt[2] = dir;

    float3x3 R = g.get_R();
    float3x3 S = make_diagonal(g.get_S());

    float3x3 cur_RS = mul(mul(cur_Rt, R), S);
    float3 row1 = cur_RS[0];
    float3 row2 = cur_RS[1];

    float cov00 = dot(row1, row1);
    float cov01 = dot(row1, row2);
    float cov11 = dot(row2, row2);
    float det = difference_of_products(cov00, cov11, cov01, cov01);
    return two_pi * sqrt(abs(det));
}

// Evaluate the normalized density (optionally applying the intensity scale).
[Differentiable]
float eval<G>(G g, float3 x)
    where G : GaussianInterface
{
    x = g.get_Sinv() * mul(g.get_Rt(), x - g.get_mu());
    float value = exp(-0.5f * dot(x, x));
    value *= g.get_cb_magnitude();
    return value;
}

[Differentiable]
float eval_scaled<G>(G g, float3 x, float3 dir)
    where G : GaussianInterface
{
    float raw = eval(g, x);
    float scaled = raw * view_scale_factor(g, dir);
    return scaled;
}

[Differentiable]
bool ray_integral_exponent_2(float3 p, float3 w, out float exponent_out, out float sqrt_Ad_out)
{
    float pn = length(p);
    float wn = length(w);
    float wtp = dot(w, p);

    float3 pn_w = pn * w;
    float3 wn_p = wn * p;
    float theta = 2.0f * atan2(length(pn_w - wn_p), length(pn_w + wn_p));

    float angle_term;
    if (theta > 1e-2f) {
        angle_term = cos(theta) - 1.0f;
    } else {
        angle_term = -0.5f * (theta * theta);
    }

    // For some reasons these double calculations doesn't have performance penalty but actually make the function
    // faster sometimes than the full single version...pipline latency hiding or something??
    double pn_d = length((double3)p);
    double wn_d = length((double3)w);
    double wtp_d = dot((double3)w, (double3)p);

    exponent_out = 0.5f * (float)(pn_d / wn_d) * angle_term * (float)(wtp_d + wn_d * pn_d);
    sqrt_Ad_out = wn;
    // exponent by construction should always be non-positive; otherwise there is numerical error.
    // Return 0 for now as this is likely to be very degenerate.
    if (exponent_out > 0.0f) {
        // printf("F %f\n", exponent_out);
        return false;
    }
    return true;
}

[Differentiable]
float ray_integral<G>(G g, RayDesc ray)
    where G : GaussianInterface
{
    float3 mu = g.get_mu();
    float3 Sinv = g.get_Sinv();
    float3x3 Rt = g.get_Rt();

    // Transform to local space.
    float3 p = Sinv * mul(Rt, ray.Origin - mu);
    float3 w = Sinv * mul(Rt, ray.Direction);

    float exponent;
    float sqrt_Ad;
    // if (!ray_integral_exponent_single(p, w, exponent, sqrt_Ad)) {
    //     if (!ray_integral_exponent_double(p, w, exponent, sqrt_Ad)) {
    //         return 0.0f;
    //     }
    // }
    if (!ray_integral_exponent_2(p, w, exponent, sqrt_Ad)) {
        return 0.0f;
    }
    float3 wd_n = w / sqrt_Ad;
    float l0d = (float)((float)sqrt_0_5 * sqrt_Ad);
    // double l1d = (Bd / (2.0 * sqrt_2 * sqrt_Ad));
    float l1d = (float)(dot(wd_n, p) / (float)sqrt_2);

    float tau0 = fma(l0d, ray.TMin, l1d);
    float tau1 = fma(l0d, ray.TMax, l1d);
    // float I =
    //     std::exp(-0.5f * (C - B * B / (4.0f * A))) * (sqrt_half_pi / sqrt_A) * (std::erf(tau1) - std::erf(tau0));
    float I = exp((float)exponent) * (sqrt_half_pi / (float)sqrt_Ad) * (erf(tau1) - erf(tau0));

    I *= g.get_cb_magnitude();
    return I;
}

[Differentiable]
float ray_integral_scaled<G>(G g, RayDesc ray)
    where G : GaussianInterface
{
    float raw = ray_integral<G>(g, ray);
    // 3dgs clamps this to 0.99
    float scaled = min(0.99f, raw * view_scale_factor(g, ray.Direction));
    return scaled;
}

[Differentiable]
float compute_linear_cdf<G>(G g, RayDesc ray)
    where G : GaussianInterface
{
    if (g.alpha_type == AlphaInterpType::Raw) {
        return 0.5f * ray_integral<G>(g, ray);
    } else if (g.alpha_type == AlphaInterpType::Scale) {
        return ray_integral_scaled<G>(g, ray);
    }
    // else {
    // ASSERT(false, "Invalid alpha interpolation type.");
    // }
    else {
        return 0.0f / 0.0f; // Return NaN to help debugging...
    }
}

GaussianRayIntegralHelper prepare_ray_integral_switch<G>(G g, float3 ro, float3 rd)
    where G : GaussianInterface
{
    float3 mu = g.get_mu();
    float3x3 Rt = g.get_Rt();
    float3 Sinv = g.get_Sinv();

    // Transform to local space.
    float3 p = Sinv * mul(Rt, ro - mu);
    float3 w = Sinv * mul(Rt, rd);

    GaussianRayIntegralHelper helper;

    float exponent;
    float sqrt_Ad;
    // if (!ray_integral_exponent_single(p, w, exponent, sqrt_Ad)) {
    //     if (!ray_integral_exponent_double(p, w, exponent, sqrt_Ad)) {
    //         helper.exp_term = float.maxValue;
    //         return helper;
    //     }
    // }
    if (!ray_integral_exponent_2(p, w, exponent, sqrt_Ad)) {
        helper.exp_term = float.maxValue;
        return helper;
    }

    float3 wd_n = w / sqrt_Ad;
    helper.l0d = (float)((float)sqrt_0_5 * sqrt_Ad);
    // double l1d = (Bd / (2.0 * sqrt_2 * sqrt_Ad));
    helper.l1d = (float)(dot(wd_n, p) / (float)sqrt_2);
    helper.exp_term = exp((float)exponent) * (sqrt_half_pi / (float)sqrt_Ad);
    helper.view_scale_factor = view_scale_factor<G>(g, rd);
    return helper;
}

float compute_linear_cdf<G>(G g, float tmin, float tmax, GaussianRayIntegralHelper h)
    where G : GaussianInterface
{
    if (!h.valid()) {
        return 0.0f;
    }

    float tau0 = fma(h.l0d, tmin, h.l1d);
    float tau1 = fma(h.l0d, tmax, h.l1d);
    float I = h.exp_term * (erf(tau1) - erf(tau0));
    I *= g.get_cb_magnitude();

    if (g.alpha_type == AlphaInterpType::Raw) {
        return 0.5f * I;
    } else if (g.alpha_type == AlphaInterpType::Scale) {
        return min(0.99f, I * h.view_scale_factor);
    }
    // else {
    // ASSERT(false, "Invalid alpha interpolation type.");
    // }
    else {
        return 0.0f / 0.0f; // Return NaN to help debugging...
    }
}

float invert_ray_integral<G>(G g, RayDesc ray, float I)
    where G : GaussianInterface
{
    float3 mu = g.get_mu();
    float3 Sinv = g.get_Sinv();
    float3x3 Rt = g.get_Rt();

    // Transform to local space.
    float3 p = Sinv * mul(Rt, ray.Origin - mu);
    float3 w = Sinv * mul(Rt, ray.Direction);

    float exponent;
    float sqrt_Ad;
    // if (!ray_integral_exponent_single(p, w, exponent, sqrt_Ad)) {
    //     if (!ray_integral_exponent_double(p, w, exponent, sqrt_Ad)) {
    //         return ray.TMin;
    //     }
    // }
    if (!ray_integral_exponent_2(p, w, exponent, sqrt_Ad)) {
        return ray.TMin;
    }

    float3 wd_n = w / sqrt_Ad;
    float l0d = (float)((float)sqrt_0_5 * sqrt_Ad);
    // double l1d = (Bd / (2.0 * sqrt_2 * sqrt_Ad));
    float l1d = (float)(dot(wd_n, p) / (float)sqrt_2);

    float tau0 = fma(l0d, ray.TMin, l1d);

    I /= exp((float)exponent) * (sqrt_half_pi / (float)sqrt_Ad);
    I /= g.get_cb_magnitude();

    I += erf(tau0);
    float tau1 = erfinv(I);
    float t = (tau1 - (float)l1d) / (float)l0d;
    // ASSERT(std::isfinite(t));
    // This should hold but numerical error...
    // ASSERT(std::isfinite(t) && t >= ray.tmin && t <= ray.tmax);
    t = clamp(t, ray.TMin, ray.TMax);
    return t;
}

float invert_ray_integral_scaled<G>(G g, RayDesc ray, float I)
    where G : GaussianInterface
{
    I /= view_scale_factor<G>(g, ray.Direction);
    return invert_ray_integral<G>(g, ray, I);
}

float invert_linear_cdf<G>(G g, RayDesc ray, float I)
    where G : GaussianInterface
{
    if (g.alpha_type == AlphaInterpType::Raw) {
        return invert_ray_integral<G>(g, ray, 2.0f * I);
    } else if (g.alpha_type == AlphaInterpType::Scale) {
        return invert_ray_integral_scaled<G>(g, ray, I);
    }
    // else {
    // ASSERT(false, "Invalid alpha interpolation type.");
    // }
    else {
        return 0.0f / 0.0f; // Return NaN to help debugging...
    }
}

////////////////////////////////////////////////////////

struct GaussianRayIntegralHelper
{
    float l0d;
    float l1d;
    float exp_term;
    float view_scale_factor;

    bool valid() { return exp_term != float.maxValue; }
}

struct Gaussian : GaussianInterface
{
    float3x3 Rt_;
    float3 Sinv_;
    float3 mu_;
    float normalization_factor;
    float magnitude_;
    AlphaInterpType alpha_type_;

    // GaussianInterface requirements (see the interface for why these are methods).
    [Differentiable] float3x3 get_R() { return R; }
    [Differentiable] float3 get_S() { return S; }
    [Differentiable] float3x3 get_Rt() { return Rt; }
    [Differentiable] float3 get_Sinv() { return Sinv; }
    [Differentiable] float3 get_mu() { return mu; }
    [Differentiable] float get_cb_magnitude() { return cb_magnitude; }

    property float3x3 R
    {
        [Differentiable]
        get { return transpose(Rt_); }
    }

    property float3 S
    {
        [Differentiable]
        get { return 1.0f / Sinv_; }
    }

    property float3x3 Rt
    {
        [Differentiable]
        get { return Rt_; }
    }

    property float3 Sinv
    {
        [Differentiable]
        get { return Sinv_; }
    }

    property float3 mu
    {
        [Differentiable]
        get { return mu_; }
    }

    property float cb_magnitude
    {
        [Differentiable]
        get { return normalization_factor * magnitude_; }
    }

    property float magnitude
    {
        [Differentiable]
        get { return magnitude_; }
    }

    property AlphaInterpType alpha_type
    {
        get {
            return alpha_type_;
        }
    }
}

struct SGGX
{
    float S_xx;
    float S_xy, S_yy;
    float S_xz, S_yz, S_zz;

    __init()
    {
        // clang-format off
        S_xx = 1.0f;
        S_xy = 0.0f; S_yy = 1.0f;
        S_xz = 0.0f; S_yz = 0.0f; S_zz = 1.0f;
        // clang-format on
    }

    __init(float3x3 S)
    {
        // Assume S is valid.
        S_xx = S[0][0];
        S_yy = S[1][1];
        S_zz = S[2][2];
        S_xy = S[1][0];
        S_xz = S[2][0];
        S_yz = S[2][1];
    }

    float3x3 to_matrix()
    {
        float3x3 S;
        // clang-format off
        S[0][0] = S_xx; S[0][1] = S_xy; S[0][2] = S_xz;
        S[1][0] = S_xy; S[1][1] = S_yy; S[1][2] = S_yz;
        S[2][0] = S_xz; S[2][1] = S_yz; S[2][2] = S_zz;
        // clang-format on
        return S;
    }

    float sigma(float3 wi)
    {
        const float sigma_squared = wi.x * wi.x * S_xx + wi.y * wi.y * S_yy + wi.z * wi.z * S_zz +
                                    2.0f * (wi.x * wi.y * S_xy + wi.x * wi.z * S_xz + wi.y * wi.z * S_yz);
        // TODO: not great...
        return sqrt(max(sigma_squared, 1e-12f));
    }

    float eval_D(float3 wm)
    {
        const float detS = determinant(to_matrix());
        // NOTE: the original implementation suffers from catastrophic cancellation when S approaches degeneration...
        // const float detS =
        //     S_xx * S_yy * S_zz - S_xx * S_yz * S_yz - S_yy * S_xz * S_xz - S_zz * S_xy * S_xy + 2.0f * S_xy * S_xz *
        //     S_yz;
        const float den =
            wm.x * wm.x * (S_yy * S_zz - S_yz * S_yz) + wm.y * wm.y * (S_xx * S_zz - S_xz * S_xz) +
            wm.z * wm.z * (S_xx * S_yy - S_xy * S_xy) +
            2.0f * (wm.x * wm.y * (S_xz * S_yz - S_zz * S_xy) + wm.x * wm.z * (S_xy * S_yz - S_yy * S_xz) +
                    wm.y * wm.z * (S_xy * S_xz - S_xx * S_yz));

        if (den == 0.0f) {
            // TODO: not great...
            return 0.0f;
        }
        float D = pow(abs(detS), 1.5f) / (pi * den * den);
        // ASSERT(std::isfinite(D));
        return D;
    }

    float eval_Dvis(float3 wi, float3 wm) { return saturate(dot(wi, wm)) * eval_D(wm) / sigma(wi); }

    float3 sample_Dvis(float3 wi, float2 rnd)
    {
        float U1 = rnd[0];
        float U2 = rnd[1];

        // generate sample (u, v, w)
        const float r = sqrt(U1);
        const float phi = two_pi * U2;
        const float u = r * cos(phi);
        const float v = r * sin(phi);
        const float w = sqrt(1.0f - u * u - v * v);

        // build orthonormal basis
        float3 wk, wj;
        orthonormal_basis(wi, wk, wj);

        // project S in this basis
        const float S_kk = wk.x * wk.x * S_xx + wk.y * wk.y * S_yy + wk.z * wk.z * S_zz +
                           2.0f * (wk.x * wk.y * S_xy + wk.x * wk.z * S_xz + wk.y * wk.z * S_yz);
        const float S_jj = wj.x * wj.x * S_xx + wj.y * wj.y * S_yy + wj.z * wj.z * S_zz +
                           2.0f * (wj.x * wj.y * S_xy + wj.x * wj.z * S_xz + wj.y * wj.z * S_yz);
        const float S_ii = wi.x * wi.x * S_xx + wi.y * wi.y * S_yy + wi.z * wi.z * S_zz +
                           2.0f * (wi.x * wi.y * S_xy + wi.x * wi.z * S_xz + wi.y * wi.z * S_yz);
        const float S_kj = wk.x * wj.x * S_xx + wk.y * wj.y * S_yy + wk.z * wj.z * S_zz +
                           (wk.x * wj.y + wk.y * wj.x) * S_xy + (wk.x * wj.z + wk.z * wj.x) * S_xz +
                           (wk.y * wj.z + wk.z * wj.y) * S_yz;
        const float S_ki = wk.x * wi.x * S_xx + wk.y * wi.y * S_yy + wk.z * wi.z * S_zz +
                           (wk.x * wi.y + wk.y * wi.x) * S_xy + (wk.x * wi.z + wk.z * wi.x) * S_xz +
                           (wk.y * wi.z + wk.z * wi.y) * S_yz;
        const float S_ji = wj.x * wi.x * S_xx + wj.y * wi.y * S_yy + wj.z * wi.z * S_zz +
                           (wj.x * wi.y + wj.y * wi.x) * S_xy + (wj.x * wi.z + wj.z * wi.x) * S_xz +
                           (wj.y * wi.z + wj.z * wi.y) * S_yz;

        // compute normal
        float sqrtDetSkji = sqrt(abs(S_kk * S_jj * S_ii - S_kj * S_kj * S_ii - S_ki * S_ki * S_jj - S_ji * S_ji * S_kk +
                                     2.0f * S_kj * S_ki * S_ji));
        // clamp the values inside sqrt to avoid numerical errors with delta distribution
        // TODO: this eps is not great either...
        const float eps = 1e-5f;
        float inv_sqrtS_ii = 1.0f / sqrt(max(S_ii, eps));
        float tmp = sqrt(max(S_jj * S_ii - S_ji * S_ji, eps));
        float3 Mk = float3(sqrtDetSkji / tmp, 0.0f, 0.0f);
        float3 Mj = float3(-inv_sqrtS_ii * (S_ki * S_ji - S_kj * S_ii) / tmp, inv_sqrtS_ii * tmp, 0);
        float3 Mi = float3(inv_sqrtS_ii * S_ki, inv_sqrtS_ii * S_ji, inv_sqrtS_ii * S_ii);
        float3 wm_kji = normalize(u * Mk + v * Mj + w * Mi);
        // DEBUG
        // if (!wm_kji.allFinite()) {
        //    printf("%f | %f | %f | %f | %f | %f| (%f, %f, %f)\n", S_xx, S_yy, S_zz, S_xy, S_xz, S_yz, wi.x(), wi.y(),
        //           wi.z());
        //}
        // ASSERT(wm_kji.allFinite());
        // rotate back to world basis
        return wm_kji.x * wk + wm_kji.y * wj + wm_kji.z * wi;
    }
}

struct GaussianMaterial
{
    SGGX sggx;
    float3x3 sggx_eigen_vectors; // columns
    float3 sggx_sigma2;
    PrincipleBSDFClosure closure;

    int light_index;

    Optional<float3> delta_ndf()
    {
        if (sggx.S_xz == 0.0f && sggx.S_yz == 0.0f && sggx.S_zz == 0.0f) {
            return float3(sggx.S_xx, sggx.S_xy, sggx.S_yy);
        } else
            return {};
    }

    float3 eval_simple(float3 wo, float3 wi, float2 u)
    {
        float3 wm;
        if (let n = delta_ndf()) {
            wm = n;
            if (dot(wo, wm) < 0.0f) {
                wm = -wm;
            }
        } else {
            wm = sggx.sample_Dvis(wo, u);
        }

        float3x3 sh_frame = orthonormal_basis_to_local(wm);
        float3 wo_local = mul(sh_frame, wo);
        float3 wi_local = mul(sh_frame, wi);
        return closure.eval(wo_local, wi_local);
    }

    // float3 eval(float3 wo, float3 wi, float2 u1, float2 u2, float3 u3)
    // {
    //     static const float mis_stoc_eval_threshold = 0.0f;
    //     if (let n = delta_ndf()) {
    //         float3 wm = n;
    //         if (dot(wo, wm) < 0.0f) {
    //             wm = -wm;
    //         }
    //         float3x3 sh_frame = orthonormal_basis_to_local(wm);
    //         float3 wo_local = mul(sh_frame, wo);
    //         float3 wi_local = mul(sh_frame, wi);
    //         return closure.eval(wo_local, wi_local);
    //     } else if (determinant(sggx.to_matrix()) < mis_stoc_eval_threshold) {
    //         float3 wm = sggx.sample_Dvis(wo, u1);
    //         float3x3 sh_frame = orthonormal_basis_to_local(wm);
    //         float3 wo_local = mul(sh_frame, wo);
    //         float3 wi_local = mul(sh_frame, wi);
    //         return closure.eval(wo_local, wi_local);
    //     } else {
    //         float3 wm = sggx.sample_Dvis(wo, u1);
    //         float pdf_Dvis = sggx.eval_Dvis(wo, wm);
    //         return eval_diffuse(wo, wi, wm, pdf_Dvis, u2) + eval_specular(wo, wi, wm, pdf_Dvis, u3);
    //     }
    // }

    float3 sample(float3 wo, out float3 wi, float2 u_wm, float u_lobe, float2 u_wi)
    {
        float3 wm;
        if (let n = delta_ndf()) {
            wm = n;
            if (dot(wo, wm) < 0.0f) {
                wm = -wm;
            }
        } else {
            wm = sggx.sample_Dvis(wo, u_wm);
        }

        float3x3 sh_frame = orthonormal_basis_to_local(wm);
        float3 wo_local = mul(sh_frame, wo);

        BSDFSample s = closure.sample(wo_local, u_lobe, u_wi);
        // wi = sh_frame.to_world(s.wi);
        // TODO: double check
        wi = mul(s.wi, sh_frame);
        return s.beta;
    }

    float mis_pdf(float3 wo, float3 wi)
    {
        if (let n = delta_ndf()) {
            float3 wm = n;
            if (dot(wo, wm) < 0.0f) {
                wm = -wm;
            }
            float3x3 sh_frame = orthonormal_basis_to_local(wm);
            float3 wo_local = mul(sh_frame, wo);
            float3 wi_local = mul(sh_frame, wi);
            return closure.pdf(wo_local, wi_local);
        }
        // vec3 wm = sggx.sample_Dvis(wo, rng.next2d());
        // float pdf_Dvis = sggx.eval_Dvis(wo, wm);
        // std::pair<vec3, float> Dvis_strat = {wm, pdf_Dvis};
        // float pdf_diffuse = mis_Dvis_dot(wo, wi, Dvis_strat, rng);
        float3 wh = normalize(wo + wi);
        float pdf_diffuse = inv_pi * saturate(dot(wh, wo));

        // int max_index;
        // float max_sigma2 = sggx_sigma2.maxCoeff(&max_index);
        int max_index = 0;
        float max_sigma2 = sggx_sigma2[0];
        for (int i = 1; i < 3; ++i) {
            if (sggx_sigma2[i] > max_sigma2) {
                max_sigma2 = sggx_sigma2[i];
                max_index = i;
            }
        }

        float3 roughen_sigma2;
        roughen_sigma2[max_index] = max_sigma2;
        for (int i = 1; i < 3; ++i) {
            roughen_sigma2[(max_index + i) % 3] =
                min(max_sigma2, sggx_sigma2[(max_index + i) % 3] + max_sigma2 * closure.ax * closure.ay);
        }
        float3x3 S_roughen = mul(sggx_eigen_vectors, mul(make_diagonal(roughen_sigma2), transpose(sggx_eigen_vectors)));
        SGGX sggx_roughen = SGGX(S_roughen);

        // vec3 wh = (wo + wi).normalized();
        float pdf_specular = sggx_roughen.eval_Dvis(wo, wh);

        // TODO:
        float weight_diffuse = (1.0f - closure.metallic) * luminance(closure.basecolor) * inv_pi;
        float weight_specular = 1.0f;

        return (weight_specular * pdf_specular + weight_diffuse * pdf_diffuse) / (weight_specular + weight_diffuse);
    }
}

// Gammell, Jonathan D., and Timothy D. Barfoot. "The probability density function of a transformation-based
// hyperellipsoid sampling technique." arXiv preprint arXiv:1404.1347 (2014).
float3 sample_uniform_ellipsoid(float3x3 L, float3 center, float2 u, out float3 sph)
{
    float3 p = sample_uniform_sphere(u);
    sph = p;
    return mul(L, p) + center;
}

// The input matrix must be symmetric, so only the unique elements
// must be specified: a00, a01, and a11.
// [a00 a01]
// [... a11]
// if sortType = 0, then eigenvalues/vectors are not sorted
// if sortType = 1, then eigenvalues/vectors are sorted in ascending order of abs values: |eval0| <= |eval1|.
// if sortType = -1, then eigenvalues/vectors are sorted in descending order of abs values.

void symeig2x2(float a00, float a01, float a11, out float2 eval, out float2 evec[2], int sortType = 1)
{
    // Normalize (c2,s2) robustly, avoiding floating-point overflow
    // in the sqrt call.
    float zero = 0, one = 1, half_ = 0.5;
    float c2 = half_ * (a00 - a11), s2 = a01;
    float maxAbsComp = max(fabs(c2), fabs(s2));
    if (maxAbsComp > zero) {
        c2 /= maxAbsComp; // in [-1,1]
        s2 /= maxAbsComp; // in [-1,1]
        float length = sqrt(c2 * c2 + s2 * s2);
        c2 /= length;
        s2 /= length;
        if (c2 > zero) {
            c2 = -c2;
            s2 = -s2;
        }
    } else {
        c2 = -one;
        s2 = zero;
    }

    float s = sqrt(half_ * (one - c2)); // >= 1/sqrt(2)
    float c = half_ * s2 / s;

    float csqr = c * c, ssqr = s * s, mid = s2 * a01;
    float2 diagonal = float2(csqr * a00 + mid + ssqr * a11, csqr * a11 - mid + ssqr * a00);

    if (sortType == 0 || (float)(sortType)*abs(diagonal[0]) <= (float)(sortType)*abs(diagonal[1])) {
        eval[0] = diagonal[0];
        eval[1] = diagonal[1];
        evec[0][0] = c;
        evec[0][1] = s;
        evec[1][0] = -s;
        evec[1][1] = c;
    } else {
        eval[0] = diagonal[1];
        eval[1] = diagonal[0];
        evec[0][0] = s;
        evec[0][1] = -c;
        evec[1][0] = c;
        evec[1][1] = s;
    }
}

// Corresponding to origin
Tuple<bool, float3, float3, float3, float, float> ellipsoid_to_ellipse(float3 mu, float3x3 M, float3x3 Minv)
{
    // ellipsoid to sphere
    float3 pb = mul(Minv, mu);

    // sphere to disk
    float theta = asin(clamp(1.0f / length(pb), -1.0f, 1.0f));
    theta = clamp(theta, -0.5f * pi, 0.5f * pi);
    float3 pc = sqr(cos(theta)) * pb;
    float pc_norm = length(pc);
    if (pc_norm == 0.0f) {
        return { false, float3(0), float3(0), float3(0), 0.0f, 0.0f };
    }
    float radius = tan(theta) * pc_norm;
    float3 C1, C2;
    orthonormal_basis(pc / pc_norm, C1, C2);

    // disk to ellipse
    float3 pd = mul(M, pc);
    float3 D1_ = mul(M, radius * C1);
    float3 D2_ = mul(M, radius * C2);

    // ellipse principal axes
    float Q00 = dot(D1_, D1_);
    float Q01 = dot(D1_, D2_);
    float Q11 = dot(D2_, D2_);
    float2 eigenvalues;
    float2 eigenvectors[2];
    symeig2x2(Q00, Q01, Q11, eigenvalues, eigenvectors);
    float3 D1 = eigenvectors[0][0] * D1_ + eigenvectors[0][1] * D2_;
    D1 = normalize(D1);
    float3 D2 = eigenvectors[1][0] * D1_ + eigenvectors[1][1] * D2_;
    D2 = normalize(D2);
    // Eigen::SelfAdjointEigenSolver<mat2> es;
    // es.computeDirect(Q);
    // mat2 eigenvectors = es.eigenvectors(); // columns
    // vec2 eigenvalues = es.eigenvalues();
    // vec3 D1 = eigenvectors(0, 0) * D1_ + eigenvectors(1, 0) * D2_;
    // D1.normalize();
    // vec3 D2 = eigenvectors(0, 1) * D1_ + eigenvectors(1, 1) * D2_;
    // D2.normalize();

    float d1 = sqrt(eigenvalues[0]);
    float d2 = sqrt(eigenvalues[1]);
    // if (!(D1.allFinite() && D2.allFinite() && std::isfinite(d1) && d1 > 0.0f && std::isfinite(d2) && d2 > 0.0f)) {
    //     printf("(%f, %f, %f), (%f, %f, %f, %f, %f, %f, %f, %f, %f), (%f, %f, %f, %f, %f, %f, %f, %f, %f)\n", mu.x(),
    //            mu.y(), mu.z(), M(0, 0), M(0, 1), M(0, 2), M(1, 0), M(1, 1), M(1, 2), M(2, 0), M(2, 1), M(2, 2),
    //            Minv(0, 0), Minv(0, 1), Minv(0, 2), Minv(1, 0), Minv(1, 1), Minv(1, 2), Minv(2, 0), Minv(2, 1),
    //            Minv(2, 2));
    // }
    // ASSERT(D1.allFinite() && D2.allFinite() && std::isfinite(d1) && d1 > 0.0f && std::isfinite(d2) && d2 > 0.0f);
    return { true, pd, D1, D2, d1, d2 };
}

struct GaussianLight : ILight
{
    __init(float3 mu_, float3x3 M_, float3x3 Minv_, float3x3 L_, float3x3 RSinv_, float surface_area_, float3 Le_,
           uint32_t prim_id_)
    {
        mu = mu_;
        M = M_;
        Minv = Minv_;
        L = L_;
        RSinv = RSinv_;
        surface_area = surface_area_;
        Le = Le_;
        prim_id = prim_id_;
    }

    bool delta_position() { return false; }
    bool delta_direction() { return false; }
    bool delta() { return delta_direction() || delta_position(); }

    LightSample sample(float3 p_shade, float2 u, LightSystem system)
    {
        LightSample s;

        float3 p_shade_local = mul(RSinv, p_shade - mu);
        float3 p;
        float3 n;
        if (length_sqr(p_shade_local) <= 1.0f) {
            float3 p_sph;
            p = sample_uniform_ellipsoid(L, mu, u, p_sph);
            s.pdf_wi = 1.0f / surface_area;
            n = normalize(mul(transpose(RSinv), mul(RSinv, p_sph)));
        } else {
            // Convert to disk corresponding to p_shade
            let e = ellipsoid_to_ellipse(mu - p_shade, M, Minv);
            // auto [succ, pd, D1, D2, d1, d2]
            bool succ = e._00;
            float3 pd = e._01;
            float3 D1 = e._02;
            float3 D2 = e._03;
            float d1 = e._04;
            float d2 = e._05;
            if (!succ) {
                s.wi_dist = 0.0f;
                s.pdf_wi = 0.0f;
                s.Le_beta = float3(0.0f);
                return s;
            }
            float2 p_disk_local = sample_disk(u);
            p = p_disk_local.x * d1 * D1 + p_disk_local.y * d2 * D2 + pd + p_shade;

            s.pdf_wi = 1.0f / (pi * d1 * d2);
            n = cross(D1, D2);
        }

        s.wi = p - p_shade;
        float wi_dist2 = length_sqr(s.wi);
        if (wi_dist2 == 0.0f) {
            s.wi_dist = 0.0f;
            s.pdf_wi = 0.0f;
            s.Le_beta = float3(0.0f);
            return s;
        }
        s.wi_dist = sqrt(wi_dist2);
        s.wi /= s.wi_dist;

        float absdot = abs(dot(n, s.wi));
        if (absdot == 0.0f) {
            s.wi_dist = 0.0f;
            s.pdf_wi = 0.0f;
            s.Le_beta = float3(0.0f);
            return s;
        }
        s.pdf_wi *= (wi_dist2 / absdot);

        // Need to push out wi_dist to avoid self occlusion; to be improved
        const float shadow_eps = 1e-2f;
        {
            float3 Qd = mul(RSinv, s.wi);
            float3 Qf = mul(RSinv, (p_shade - mu));

            float a = dot(Qd, Qd);
            float b_ = dot(-Qd, Qf);
            float c = dot(Qf, Qf) - 1.0;

            // As on the CPU: when the ellipsoid test fails, keep the sample and leave wi_dist as it is.
            float t0, t1;
            if (a == 0.0) {
                if (b_ != 0.0) {
                    t0 = t1 = 0.5 * c / b_;
                    s.wi_dist = max(t0 - shadow_eps, 0.0f);
                }
            } else {
                float discrim = 1.0 - length_sqr(Qf + b_ / a * Qd);
                if (discrim >= 0.0) {
                    float sqrt_ad = sqrt(a * discrim);

                    float q;
                    if (b_ < 0.0) {
                        q = b_ - sqrt_ad;
                    } else {
                        q = b_ + sqrt_ad;
                    }
                    t0 = q / a;
                    t1 = c / q;
                    if (t0 > t1)
                        swap(t0, t1);

                    if (t0 > 0.0f) {
                        s.wi_dist = max(t0 - shadow_eps, 0.0f);
                    } else if (t1 > 0.0f) {
                        s.wi_dist = max(t1 - shadow_eps, 0.0f);
                    }
                }
            }
        }
        s.Le_beta = Le / s.pdf_wi;
        return s;
    }

    float pdf(float3 p_shade, float3 wi, float wi_dist, LightSystem system)
    {
        // Assume already hit (tested by external intersector)
        float pdf;
        float3 p_shade_local = mul(RSinv, (p_shade - mu));
        float3 n;
        if (length_sqr(p_shade_local) <= 1.0f) {
            pdf = 1.0f / surface_area;
            float3 p = p_shade + wi * wi_dist;
            float3 p_sph = mul(RSinv, (p - mu));
            n = normalize(mul(transpose(RSinv), mul(RSinv, p_sph)));
        } else {
            let e = ellipsoid_to_ellipse(mu - p_shade, M, Minv);
            // auto [succ, pd, D1, D2, d1, d2]
            bool succ = e._00;
            float3 pd = e._01;
            float3 D1 = e._02;
            float3 D2 = e._03;
            float d1 = e._04;
            float d2 = e._05;
            if (!succ) {
                return 0.0f;
            }
            pdf = 1.0f / (pi * d1 * d2);
            n = cross(D1, D2);
            // NOTE:
            wi_dist = dot(pd, n) / dot(wi, n);
        }

        float absdot = abs(dot(n, wi));
        if (absdot == 0.0f) {
            return 0.0f;
        }
        pdf *= (sqr(wi_dist) / absdot);
        return pdf;
    }

    float3 mu;
    float3x3 M;
    float3x3 Minv;
    float3x3 L;
    float3x3 RSinv;
    float surface_area;
    float3 Le;

    uint32_t prim_id;
}

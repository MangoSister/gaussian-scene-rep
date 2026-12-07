#pragma once
#include "gaussian_decode_stats.h"
#include "gaussian_material.h"
#include "gaussian_render_profile.h"
#include "ks/aabb.h"
#include "ks/camera.h"
#include "ks/config.h"
#include "ks/distrib.h"
#include "ks/light.h"
#include "ks/maths.h"
#include "ks/render_target.h"
#include "ks/sobol.h"

#include <functional>
#include <memory>
#include <unordered_set>
#include <utility>

enum AlphaInterpType
{
    Raw,
    Scale, // Remap from 3DGS. See Appendix A.
};

// Decomposition of a similarity transform (rotation + translation + uniform
// scale) into its rotation quaternion and uniform scale factor.
struct SimilarityDecomp
{
    ks::quat rotate = ks::quat::Identity();
    float scale = 1.0f;
};
// Decompose the 3x3 linear block of a similarity transform. Assumes uniform
// positive scale (no shear, no mirroring) -- the assumption load_from_ply has
// always made.
SimilarityDecomp decompose_similarity(const ks::Transform &t);
// Apply a similarity transform to raw Gaussian params in place. Mirrors the
// per-Gaussian transform math in GaussianSceneAsset::load_from_ply; reused by
// the on-the-fly .gsrc decode path.
void apply_similarity_to_params(const ks::Transform &t, const SimilarityDecomp &d, ks::vec3 &mu, ks::quat &q,
                                ks::vec3 &scale);
// Apply a similarity transform to an SGGX NDF in place: rotates a delta normal,
// or rotates the SGGX tensor (S' = R S R^T).
void apply_similarity_to_sggx(const ks::Transform &t, const SimilarityDecomp &d, SGGX &sggx);

struct Gaussian
{
    Gaussian() = default;

    Gaussian(ks::vec3 mu, const ks::quat rotation, ks::vec3 scale, float intensity_scale, AlphaInterpType alpha_type)
        : mu(mu), intensity_scale(intensity_scale), alpha_type(alpha_type)
    {
        // In general we don't want to explicitly use the full covariance matrix or its inverse as they are prone to
        // numerical instability.

        // We store the inverse of the linear transform matrix (RS)^-1
        // RS is the "square root" of the covariance matrix: Sigma = (RS) * (RS)^T
        // Similarly, Sigma^-1 = ((RS)^-1)^T ((RS)^-1).
        // We only need RS^-1 for evaluating Gaussian and calculate bounding ellipsoid intersection.

        ks::mat3 R = rotation.toRotationMatrix();

        // The normal is the direction of the ellipsoid's shortest axis.
        ks::vec3 normal_tmp = ks::vec3(fabs(scale.x()), 0.0f, 0.0f);
        normal = ks::vec3(1.0f, 0.0f, 0.0f);

        if (normal_tmp.norm() > fabs(scale.y())) {
            normal_tmp = ks::vec3(0.0f, fabs(scale.y()), 0.0f);
            normal = ks::vec3(0.0f, 1.0f, 0.0f);
        }
        if (normal_tmp.norm() > fabs(scale.z())) {
            normal_tmp = ks::vec3(0.0f, 0.0f, fabs(scale.z()));
            normal = ks::vec3(0.0f, 0.0f, 1.0f);
        }

        normal = R * normal;
        // End of minimal direction calculation

        ks::mat3 S = ks::mat3::Identity();
        S(0, 0) = scale.x();
        S(1, 1) = scale.y();
        S(2, 2) = scale.z();

        RS = R * S;
        // mat3 cov = RS * RS.transpose();
        ks::mat3 Sinv = ks::mat3::Identity();
        Sinv(0, 0) = 1.0f / S(0, 0);
        Sinv(1, 1) = 1.0f / S(1, 1);
        Sinv(2, 2) = 1.0f / S(2, 2);

        RSinv = Sinv * R.transpose(); // Avoid a generic inverse

        // Need to re-calculate this if RSinv changes (say, during diff).
        normalization_factor = inv_two_pi_3_div_2 * std::abs(RSinv.determinant());

        // https://tavianator.com/2014/ellipsoid_bounding_boxes.html
        ks::vec3 ext(RS.row(0).norm(), RS.row(1).norm(), RS.row(2).norm());
        ext /= bounding_ellipsoid_scale;
        // We can also calculate the AABB on the fly from RS.
        // But that means we either store RS which is even bigger, or do a matrix inverse on RSinv, which I want to
        // avoid.
        bound.min.x() = mu.x() - ext.x();
        bound.max.x() = mu.x() + ext.x();

        bound.min.y() = mu.y() - ext.y();
        bound.max.y() = mu.y() + ext.y();

        bound.min.z() = mu.z() - ext.z();
        bound.max.z() = mu.z() + ext.z();

        ASSERT(mu.allFinite());
        ASSERT(RSinv.allFinite());
        ASSERT(bound.min.allFinite());
        ASSERT(bound.max.allFinite());
        ASSERT(std::isfinite(intensity_scale) && intensity_scale >= 0.0f);
    }

    // Evaluate the normalized density (optionally applying the intensity scale).
    template <bool apply_intensity_scale>
    float eval(ks::vec3 x) const
    {
        GSR_PROFILE_SCOPE(PS_GAUSSIAN_EVAL);
        x -= mu;
        x = (RSinv * x);

        float g = std::exp(-0.5f * x.dot(x));
        g *= normalization_factor;
        if constexpr (apply_intensity_scale) {
            g *= intensity_scale;
        }
        return g;
    }

    // exp(-0.5 (x-mu)^T Sigma^-1 (x-mu)) = c   <=>
    // (x-mu)^T Sigma^-1 (x-mu) = -2 ln(c)      <=>
    // (x-mu)^T ( 1/(-2 ln(c)) * Sigma^-1) (x-mu) = 1 (standard quadric equation) <=>
    // (x-mu)^T ( (bounding_ellipsoid_scale * RSinv)^T (bounding_ellipsoid_scale * RSinv) ) (x-mu) = 1
    static constexpr float cutoff = 0.01f;
    static const float bounding_ellipsoid_scale;

    std::pair<bool, ks::vec2> intersect_ellipsoid(const ks::Ray &ray) const
    {
        GSR_PROFILE_SCOPE(PS_INTERSECT_ELLIPSOID);
        // Modified from Haines, Eric, Johannes Günther, and Tomas Akenine-Möller. "Precision improvements for
        // ray/sphere intersection." Ray Tracing Gems.
        // We extend the method to ellipsoid. Hopefully it's still robust.
        ks::vec3 f = ray.origin - mu;
        ks::vec3 d = ray.dir;

        ks::vec3 Qd = RSinv * (bounding_ellipsoid_scale * d);
        ks::vec3 Qf = RSinv * (bounding_ellipsoid_scale * f);

        float a = Qd.dot(Qd);
        float b_ = -Qd.dot(Qf);
        float c = Qf.dot(Qf) - 1.0;

        float t0, t1;
        if (a == 0.0 && b_ == 0.0) {
            return {false, {0.0f, 0.0f}};
        }
        if (a == 0.0) {
            t0 = t1 = 0.5 * c / b_;
            ASSERT(std::isfinite(t0));
            return {true, {t0, t0}};
        }
        float discrim = 1.0 - (Qf + (b_ / a) * Qd).squaredNorm();
        if (discrim < 0.0) {
            return {false, {0.0f, 0.0f}};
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

        if (ray.tmax < t0 || ray.tmin > t1)
            return {false, {0.0f, 0.0f}};

        // NOTE: entire ray inside also counts as true.
        // if (ray.tmin > t0 && ray.tmax < t1)
        //    return false;
        ASSERT(std::isfinite(t0));
        return {true, {std::max(t0, ray.tmin), std::min(t1, ray.tmax)}};
    }

    template <bool apply_intensity_scale>
    float ray_integral(ks::Ray ray) const
    {
        GSR_PROFILE_SCOPE(PS_RAY_INTEGRAL);
        // Transform to local space.
        ks::vec3 p = RSinv * (ray.origin - mu);
        ks::vec3 w = RSinv * ray.dir;

        // float A = w.dot(w);
        // float B = 2.0f * w.dot(p);
        // float C = p.dot(p);
        // float sqrt_A = std::sqrt(A);

        // NOTE: switching to double for some calculation below.
        // The exponent (discriminant) can be very unstable when the gaussian is close to being degenerate.
        ks::vec3d pd = p.cast<double>();
        ks::vec3d wd = w.cast<double>();

        double Ad = wd.dot(wd);
        double Bd = 2.0 * wd.dot(pd);
        double Cd = pd.dot(pd);

        double sqrt_Ad = std::sqrt(Ad);

        static const double sqrt_0_5 = std::sqrt(0.5);
        static const double sqrt_2 = std::sqrt(2.0); // Must be double: float is not precise enough here.
        static const float sqrt_half_pi = std::sqrt(0.5 * ks::pi);

        double l0d = sqrt_0_5 * sqrt_Ad;
        double l1d = (Bd / (2.0 * sqrt_2 * sqrt_Ad));
        float exponent = (float)ks::difference_of_products(l1d, l1d, 0.5 * Cd, 1.0);
        // exponent by construction should always be non-positive; otherwise there is numerical error.
        // Return 0 for now as this is likely to be very degenerate.
        if (exponent > 0.0f) {
            return 0.0f;
        }

        float tau0 = std::fma((float)l0d, ray.tmin, (float)l1d);
        float tau1 = std::fma((float)l0d, ray.tmax, (float)l1d);
        // float I =
        //     std::exp(-0.5f * (C - B * B / (4.0f * A))) * (sqrt_half_pi / sqrt_A) * (std::erf(tau1) - std::erf(tau0));
        float I = std::exp(exponent) * (sqrt_half_pi / (float)sqrt_Ad) * (std::erf(tau1) - std::erf(tau0));

        I *= normalization_factor;
        if constexpr (apply_intensity_scale) {
            I *= intensity_scale;
        }
        return I;
    }

    template <bool apply_intensity_scale>
    float invert_ray_integral(ks::Ray ray, float I) const
    {
        // Transform to local space.
        ks::vec3 p = RSinv * (ray.origin - mu);
        ks::vec3 w = RSinv * ray.dir;

        // float A = w.dot(w);
        // float B = 2.0f * w.dot(p);
        // float C = p.dot(p);
        // float sqrt_A = std::sqrt(A);

        // NOTE: switching to double for some calculation below.
        // The exponent (discriminant) can be very unstable when the gaussian is close to being degenerate.
        ks::vec3d pd = p.cast<double>();
        ks::vec3d wd = w.cast<double>();

        double Ad = wd.dot(wd);
        double Bd = 2.0 * wd.dot(pd);
        double Cd = pd.dot(pd);

        double sqrt_Ad = std::sqrt(Ad);

        static const double sqrt_0_5 = std::sqrt(0.5);
        static const double sqrt_2 = std::sqrt(2.0); // Must be double: float is not precise enough here.
        static const float sqrt_half_pi = std::sqrt(0.5 * ks::pi);

        double l0d = sqrt_0_5 * sqrt_Ad;
        double l1d = (Bd / (2.0 * sqrt_2 * sqrt_Ad));
        float exponent = (float)ks::difference_of_products(l1d, l1d, 0.5 * Cd, 1.0);
        if (exponent >= 0.0f) {
            // exponent by construction should always be negative; otherwise there is numerical error.
            return ray.tmin;
        }
        float tau0 = std::fma((float)l0d, ray.tmin, (float)l1d);

        I /= std::exp(exponent) * (sqrt_half_pi / sqrt_Ad) * normalization_factor;
        if constexpr (apply_intensity_scale) {
            I /= intensity_scale;
        }
        I += std::erf(tau0);
        float tau1 = ks::erfinv(I);
        float t = (tau1 - l1d) / l0d;
        ASSERT(std::isfinite(t));
        // This should hold but numerical error...
        // ASSERT(std::isfinite(t) && t >= ray.tmin && t <= ray.tmax);
        t = std::clamp(t, ray.tmin, ray.tmax);
        return t;
    }

    float view_scale_factor(ks::vec3 dir) const
    {
        GSR_PROFILE_SCOPE(PS_VIEW_SCALE_FACTOR);
        dir = dir.normalized();
        ks::vec3 x_vec, y_vec;
        ks::orthonormal_basis(dir, x_vec, y_vec);

        ks::mat3 cur_Rt;
        cur_Rt.row(0) = x_vec;
        cur_Rt.row(1) = y_vec;
        cur_Rt.row(2) = dir;

        ks::mat3 cur_RS = cur_Rt * RS;
        ks::vec3 row1 = cur_RS.row(0);
        ks::vec3 row2 = cur_RS.row(1);

        float cov00 = row1.dot(row1);
        float cov01 = row1.dot(row2);
        float cov11 = row2.dot(row2);
        float det = ks::difference_of_products(cov00, cov11, cov01, cov01);
        return ks::two_pi * std::sqrt(std::abs(det));
    }

    float ray_integral_scaled(ks::Ray ray) const
    {
        float raw = ray_integral<true>(ray);
        // 3dgs clamps this to 0.99
        float scaled = std::min(0.99f, raw * view_scale_factor(ray.dir));
        return scaled;
    }

    float eval_scaled(ks::vec3 x, ks::vec3 dir) const
    {
        float raw = eval<true>(x);
        float scaled = raw * view_scale_factor(dir);
        return scaled;
    }

    float invert_ray_integral_scaled(ks::Ray ray, float I) const
    {
        I /= view_scale_factor(ray.dir);
        return invert_ray_integral<true>(ray, I);
    }

    ks::vec3 mu;
    ks::mat3 RSinv;
    ks::mat3 RS;
    ks::vec3 normal; // Direction of the ellipsoid's shortest axis
    ks::AABB3 bound;
    float normalization_factor;
    float intensity_scale = 1.0f;
    AlphaInterpType alpha_type;

    static constexpr float inv_two_pi_3_div_2 = 0.06349363593f; // = 1.0 / std::pow(2.0f * ks::pi, 1.5f)
};

// Modified from Embree's "Next Hit" tutorial (Apache-2.0)

struct Hit
{
    Hit() = default;

    Hit(float t0, float t1, uint32_t prim_id) : t0(t0), t1(t1), prim_id(prim_id) { is_valid_hit = true; }

    operator bool() const { return t0 != ks::inf; }

    friend bool operator<(const Hit &a, const Hit &b)
    {
        if (a.is_valid_hit != b.is_valid_hit)
            return a.is_valid_hit > b.is_valid_hit;

        if (a.t0 == b.t0) {
            return a.prim_id < b.prim_id;
        }
        return a.t0 < b.t0;
    }

    friend bool operator==(const Hit &a, const Hit &b) { return a.t0 == b.t0 && a.prim_id == b.prim_id; }

    friend bool operator<=(const Hit &a, const Hit &b)
    {
        if (a == b)
            return true;
        else
            return a < b;
    }

    friend bool operator!=(const Hit &a, const Hit &b) { return !(a == b); }

    float t0 = ks::inf;
    float t1 = -ks::inf;
    uint32_t prim_id = uint32_t(~0);

    bool is_valid_hit;
};

struct CompressedGaussianStore;

// One compressed model segment within a GaussianSceneAsset. Its Gaussians occupy
// the global index range [global_offset, global_offset + store->size()). The
// store is shared: the same .gsrc file referenced N times (e.g. instanced LoD
// trees) is read from disk once and backs N segments, each carrying its own
// per-entry transform.
struct CompressedSegment
{
    std::shared_ptr<CompressedGaussianStore> store;
    std::optional<ks::Transform> transform; // per-entry instancing transform (none => identity)
    SimilarityDecomp xform_decomp;          // cached decomposition of `transform`
    uint32_t global_offset = 0;             // first global Gaussian index of this segment
    uint32_t light_base = 0;                // first global light index for this segment's lights
};

struct GaussianSceneAsset : public ks::Configurable
{
    // Defined out-of-line in gaussian_compress.cpp, where CompressedGaussianStore
    // (held by CompressedSegment via shared_ptr) is a complete type.
    GaussianSceneAsset();
    ~GaussianSceneAsset();

    // Load from data in ply format provided by the original 3DGS paper.
    void load_from_ply(const fs::path &path, AlphaInterpType alpha_type, ks::vec3 raw_scalar,
                       std::optional<ks::Transform> transform);
    void save_to_ply(const fs::path &path);

    // Unified global Gaussian index space [0, num_gaussians()): the uncompressed
    // pool (indices [0, gaussians.size())) followed by the compressed segments.
    // The CPU kd-tree renderer goes through these accessors, so it transparently
    // handles any mix of compressed and uncompressed models.
    bool has_compressed() const { return !compressed_segments.empty(); }
    uint32_t num_gaussians() const;
    Gaussian decode_gaussian(uint32_t g) const;
    GaussianMaterial decode_material(uint32_t g) const;
    ks::AABB3 gaussian_bound(uint32_t g) const;
    // Locate the compressed segment owning global index g. Precondition:
    // g >= gaussians.size() (i.e. g is in the compressed index range).
    const CompressedSegment &find_segment(uint32_t g) const;

    struct
    {
        std::vector<ks::vec3> position;
        std::vector<ks::vec3> scale;
        std::vector<std::array<float, 4>> rotation; // (qw, qx, qy, qz)
        std::vector<float> magnitude;
    } decomposed;

    std::vector<Gaussian> gaussians;
    std::vector<GaussianMaterial> materials;
    std::vector<GaussianLight> lights;

    // Compressed model segments. Empty for an all-uncompressed scene.
    std::vector<CompressedSegment> compressed_segments;
};

struct RandomSceneArgs
{
    uint32_t n_gaussians;
    ks::AABB3 bound;
    float global_intensity_scale = 1.0f;

    ks::vec3 sggx_w = ks::vec3(0.0f, 0.0f, 1.0f);
    float sggx_sigma = 1.0f;
    bool sggx_surface = true;

    float mat_alpha = 1.0f;
    float mat_metallic = 0.0f;

    uint32_t rng_seed = 0;
};

std::unique_ptr<GaussianSceneAsset> create_random_scene(const RandomSceneArgs &args);

std::unique_ptr<GaussianSceneAsset> create_gaussian_scene_asset(const ks::ConfigArgs &args);

struct SelfOccludeState
{
    uint32_t prim_idx = uint32_t(-1);
    ks::vec3 normal = ks::vec3::Zero();
    ks::vec3 mu = ks::vec3::Zero();
    float normal_filter_threshold = 0.0f;
};

struct RayEx
{
    RayEx() = default;

    explicit RayEx(const ks::Ray &ray) : r(ray) {}
    RayEx(const ks::vec3 &origin, const ks::vec3 &dir, float tmin, float tmax) : r(origin, dir, tmin, tmax), prev() {}
    RayEx(const ks::vec3 &origin, const ks::vec3 &dir, float tmin, float tmax, uint32_t prev_prim_idx,
          const Gaussian &prev_prim, float normal_filter_threshold)
        : r(origin, dir, tmin, tmax), prev{prev_prim_idx, prev_prim.normal, prev_prim.mu, normal_filter_threshold}
    {
        r.extra = &prev;
    }

    RayEx(const RayEx &other) : r(other.r), prev(other.prev) { r.extra = &prev; }
    RayEx &operator=(const RayEx &other)
    {
        if (this == &other) {
            return *this;
        }
        r = other.r;
        prev = other.prev;
        r.extra = &prev;
        return *this;
    }

    RayEx(RayEx &&other) : r(std::move(other.r)), prev(std::move(other.prev)) { r.extra = &prev; }
    RayEx &operator=(RayEx &&other)
    {
        if (this == &other) {
            return *this;
        }
        r = std::move(other.r);
        prev = std::move(other.prev);
        r.extra = &prev;
        return *this;
    }

    operator ks::Ray() const { return r; }

    ks::Ray *operator->() { return &r; }
    const ks::Ray *operator->() const { return &r; }

    ks::Ray &operator*() { return r; }
    const ks::Ray &operator*() const { return r; }

    ks::Ray r;
    SelfOccludeState prev;
};

inline bool is_self_occluded(uint32_t prev_prim_idx, const ks::vec3 &prev_mu, const ks::vec3 &prev_normal,
                             uint32_t prim_idx, const ks::vec3 &mu, const ks::vec3 &normal, float bounce_offset)
{
    if (prev_prim_idx == uint32_t(-1)) {
        return false;
    }

    if (prev_prim_idx == prim_idx) {
        return true;
    }

    if (bounce_offset >= 0) {
        return false;
    }

    ks::vec3 center_connection = (prev_mu - mu).normalized();

    if (std::abs(center_connection.dot(prev_normal)) < std::abs(bounce_offset) &&
        std::abs(center_connection.dot(normal)) < std::abs(bounce_offset)) {
        return true;
    }

    return false;
}

inline bool is_self_occluded(const ks::Ray &ray, uint32_t prim_idx, const Gaussian &p)
{
    const SelfOccludeState *prev = reinterpret_cast<const SelfOccludeState *>(ray.extra);
    if (!prev) {
        return false;
    }
    bool test = is_self_occluded(prev->prim_idx, prev->mu, prev->normal, prim_idx, p.mu, p.normal,
                                 prev->normal_filter_threshold);
    return test;
}

//-----------------------------------------------------------------------------
// [CPU kd-tree based acceleration structure for gaussian scene]
//-----------------------------------------------------------------------------

struct alignas(8) KdTreeNode
{
    void init_leaf(std::span<const int> prim_nums, std::vector<int> *primitive_indices)
    {
        flags = 3 | (prim_nums.size() << 2);
        // Store primitive ids for leaf node
        if (prim_nums.size() == 0)
            one_primitive_index = 0;
        else if (prim_nums.size() == 1)
            one_primitive_index = prim_nums[0];
        else {
            primitive_indices_offset = primitive_indices->size();
            for (int pn : prim_nums)
                primitive_indices->push_back(pn);
        }
    }

    void init_interior(int axis, int above_child, float s)
    {
        split = s;
        flags = axis | (above_child << 2);
    }

    float split_pos() const { return split; }
    int n_primitives() const { return flags >> 2; }
    int split_axis() const { return flags & 3; }
    bool is_leaf() const { return (flags & 3) == 3; }
    int above_child() const { return flags >> 2; }

    union {
        float split;                  // Interior
        int one_primitive_index;      // Leaf
        int primitive_indices_offset; // Leaf
    };

  private:
    uint32_t flags;
};

struct BoundEdge;

struct FreeFlightSample
{
    FreeFlightSample() : hit(), pr(0.0f), tsat(ks::inf) {}

    operator bool() const { return hit.prim_id != (uint32_t)(~0); }

    Hit hit;
    union {
        float pr;  // if hit: probability of sampling the particular primitive
        float cdf; // if no hit: cdf accumulated so far
    };
    float tsat; // also recording saturating distance if requested?
    // The decoded winning Gaussian (valid only when this sample is a hit). Carried
    // out so downstream consumers don't re-decode prim_id from the compressed store.
    Gaussian gaussian;
};

struct SampleFreeFlightPayload
{
    void clear()
    {
        candidates.clear();
        sweepline_events.clear();
        sweepline_inflight.clear();
    }

    struct SweeplineEventMark
    {
        SweeplineEventMark() = default;
        SweeplineEventMark(bool begin, uint32_t cand_idx) : begin((uint32_t)begin), cand_idx(cand_idx) {}

        uint32_t begin : 1;
        uint32_t cand_idx : 31;
    };

    // A primitive overlapping the leaf being sampled. The decoded Gaussian is
    // stored once here so the sweep and the Newton solve reuse it instead of
    // re-decoding from the compressed store on every access.
    struct Candidate
    {
        Hit hit;
        float pr;
        Gaussian gaussian;
    };

    std::vector<Candidate> candidates;
    std::vector<std::pair<float, SweeplineEventMark>> sweepline_events;
    std::unordered_set<uint32_t> sweepline_inflight;
};

struct KdNodeToVisit
{
    const KdTreeNode *node;
    float tmin, tmax;
};

struct no_op
{
    template <class... Args>
    constexpr bool operator()(Args &&...) const
    {
        return true;
    }
};

struct GaussianKdTreeAccel
{
    // Kd-tree implementation is based on pbrt-v4.
    // `use_memo` enables the per-thread direct-mapped decode cache for prim(); the cache is
    // a pure speedup on both compressed (avoids re-decode) and uncompressed (avoids re-loading
    // the 144 B Gaussian struct from a multi-GB pool) paths.
    // `aabb_prefilter` enables the per-prim AABB cheap test before the ellipsoid test.
    GaussianKdTreeAccel(const GaussianSceneAsset &asset, int isect_cost = 5, int traversal_cost = 1,
                        float empty_bonus = 0.5, int maxPrims = 1, int max_depth = -1, bool use_memo = true,
                        bool aabb_prefilter = true);
    // Decode a primitive by global index (uncompressed pool or compressed segment).
    // Defined out-of-line in gaussian.cpp: for a compressed asset it goes through a
    // per-thread direct-mapped decode cache (gated by use_memo, tagged by cache_gen)
    // that collapses the redundant re-decodes of a Gaussian straddling many leaves.
    Gaussian prim(int i) const;

    void build_recursive(int node_num, const ks::AABB3 &bounds, const std::vector<ks::AABB3> &prim_bounds,
                         std::span<const int> prim_nums, int depth, std::vector<BoundEdge> edges[3],
                         std::span<int> prims0, std::span<int> prims1, int bad_refines);

    static constexpr int max_to_visit = 64;

    // Callback signature: bool callback(const Hit &hit, const Gaussian &decoded);
    // The decoded Gaussian for hit.prim_id is supplied so the callback need not
    // re-decode it. Return false means terminating the traversal.
    template <typename Callback, typename NodeCallback = no_op>
    void intersect_all(ks::Ray ray, const Callback &prim_fn, NodeCallback &&node_fn = NodeCallback()) const;

    // TODO: amortize multiple samples in one pass?
    // TODO: the retured pdf calculation is wrong: need to account for all possible segments of the selected primitive,
    // not just the sampled segemnt.
    FreeFlightSample sample_free_flight(ks::Ray ray, float u_cdf, float u_seg, SampleFreeFlightPayload &payload,
                                        bool request_tsat = false) const;
    FreeFlightSample sample_free_flight_naive(const ks::Ray &ray, float u_cdf, float u_seg,
                                              SampleFreeFlightPayload &payload) const;
    void sweep_payload(const ks::Ray &ray, float u_cdf, float u_seg, SampleFreeFlightPayload &payload,
                       FreeFlightSample &sample, bool ambiguous, bool request_tsat) const;
    float solve_ambiguous_segments(const SampleFreeFlightPayload &payload, const ks::Ray &ray, float y) const;

    int isect_cost;
    int traversal_cost;
    int max_prims;
    float empty_bonus;
    const GaussianSceneAsset *asset = nullptr;
    std::vector<int> primitive_indices;
    std::unique_ptr<KdTreeNode[]> nodes;
    int n_alloced_nodes;
    int next_free_node;
    ks::AABB3 total_bound;

    // Per-primitive AABB, indexed by global Gaussian id. Resident for the lifetime of
    // the kd-tree to drive the cheap AABB pre-filter inside the leaf loop -- skips a
    // 121-cycle ellipsoid test (+ for the uncompressed path, a 144 B random-access load)
    // when the ray clearly misses. Built once during construction (~24 B / Gaussian).
    std::vector<ks::AABB3> prim_bounds;

    // Per-thread decode-cache tagging. cache_gen uniquely identifies this kd-tree
    // instance so stale cache entries can never false-hit; use_memo enables the cache
    // (pure speedup on both compressed and uncompressed paths).
    uint32_t cache_gen = 0;
    bool use_memo = false;
    // When true, the leaf loop calls isect_ray_aabb(prim_bounds[id], ...) before the
    // ellipsoid test. Bit-identical when toggled; gated for A/B benchmarking.
    bool aabb_prefilter = true;
};

template <typename PrimCallback, typename NodeCallback>
void GaussianKdTreeAccel::intersect_all(ks::Ray ray, const PrimCallback &prim_fn, NodeCallback &&node_fn) const
{
    // Compute initial parametric range of ray inside kd-tree extent
    float tbound[2];
    if (!ks::isect_ray_aabb(ray, total_bound, tbound)) {
        return;
    }
    ray.tmin = tbound[0];
    ray.tmax = tbound[1];
    decode_stats_begin_traversal();

    // Prepare to traverse kd-tree for ray
    ks::vec3 inv_dir(1 / ray.dir.x(), 1 / ray.dir.y(), 1 / ray.dir.z());
    ks::RayBoundHelper rb(ray); // precomputed for the per-prim AABB pre-filter below
    constexpr int max_to_visit = 64;
    KdNodeToVisit to_visit[max_to_visit];
    int to_visit_index = 0;
    // int nodes_visited = 0;

    // Traverse kd-tree nodes in order for ray
    const KdTreeNode *node = &nodes[0];
    while (node) {
        // ++nodes_visited;
        if (!node->is_leaf()) {
            // Visit kd-tree interior node
            // Compute parametric distance along ray to split plane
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
            if (n_primitives == 1) {
                int idx_one = node->one_primitive_index;
                bool aabb_ok = true;
                if (aabb_prefilter) {
                    GSR_PROFILE_COUNT(aabb_tests);
                    aabb_ok = ks::isect_ray_aabb(ray, prim_bounds[idx_one], rb);
                    if (aabb_ok) GSR_PROFILE_COUNT(aabb_passes);
                }
                if (aabb_ok) {
                    Gaussian p = prim(idx_one);
                    decode_stats_count(idx_one);
                    if (!is_self_occluded(ray, idx_one, p)) {
                        // Check one primitive inside leaf node
                        auto [hit, thit] = p.intersect_ellipsoid(ray);
                        // Intersection test range is limited to this node.
                        if (hit && !(thit[0] > ray.tmax || thit[1] < ray.tmin)) {
                            decode_stats_hit();
                            if (!prim_fn(Hit(std::max(thit[0], ray.tmin), std::min(thit[1], ray.tmax), idx_one), p)) {
                                return;
                            }
                        }
                    }
                }
            } else {
                for (int i = 0; i < n_primitives; ++i) {
                    int index = primitive_indices[node->primitive_indices_offset + i];
                    if (aabb_prefilter) {
                        GSR_PROFILE_COUNT(aabb_tests);
                        if (!ks::isect_ray_aabb(ray, prim_bounds[index], rb)) {
                            continue;
                        }
                        GSR_PROFILE_COUNT(aabb_passes);
                    }
                    Gaussian p = prim(index);
                    decode_stats_count(index);
                    if (!is_self_occluded(ray, index, p)) {
                        // Check one primitive inside leaf node
                        auto [hit, thit] = p.intersect_ellipsoid(ray);
                        // Intersection test range is limited to this node.
                        if (hit && !(thit[0] > ray.tmax || thit[1] < ray.tmin)) {
                            decode_stats_hit();
                            if (!prim_fn(Hit(std::max(thit[0], ray.tmin), std::min(thit[1], ray.tmax), index), p)) {
                                return;
                            }
                        }
                    }
                }
            }

            if (!node_fn()) {
                return;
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
}

struct GaussianScene
{
    GaussianScene() = default;

    GaussianScene(const GaussianScene &other) = delete;
    GaussianScene(GaussianScene &&other) = delete;
    GaussianScene &operator=(const GaussianScene &other) = delete;
    GaussianScene &operator=(GaussianScene &&other) = delete;

    // Forwards to GaussianKdTreeAccel ctor. SAH params, use_memo, and the AABB
    // pre-filter gate are exposed so render_cpu can drive them from an optional
    // `[accel]` TOML block.
    void build_accel(int isect_cost = 5, int traversal_cost = 1, float empty_bonus = 0.5f, int max_prims = 1,
                     int max_depth = -1, bool use_memo = true, bool aabb_prefilter = true);

    std::pair<FreeFlightSample, GaussianMaterial> sample_free_flight(const ks::Ray &ray, float rnd, float u_seg,
                                                                     SampleFreeFlightPayload &payload,
                                                                     bool naive = false) const;
    // TODO: can we have a stochastic version for efficiency trade-off?
    float eval_tr(const ks::Ray &ray, ks::RNG *rng) const;

    std::pair<float, GaussianMaterial> sample_free_flight_exp_decomp(const ks::Ray &ray, ks::RNG &rng) const;

    float eval_tr_exp(const ks::Ray &ray, ks::RNG *rng) const;

    const GaussianSceneAsset *scene = nullptr;
    std::unique_ptr<GaussianKdTreeAccel> accel;
    const MaterialEditer *material_editor = nullptr;
};

struct CPURendererInput
{
    const GaussianScene *scene = nullptr;
    bool output_albedo = false; // Albedo AOV, e.g. for the OptiX denoiser

    const ks::Camera *camera = nullptr;
    const ks::PixelFilter *pixel_filter = nullptr;
    const ks::LightSampler *light_sampler = nullptr;
    bool include_background = true;
    ks::color3 backdrop = ks::color3::Zero();

    int bounces = 1;
    int render_width = 512;
    int render_height = 512;
    int crop_start_x = 0;
    int crop_start_y = 0;
    int crop_width = 0;
    int crop_height = 0;
    int spp = 1;
    int rng_seed = 0;
    float bounce_offset = 0.;

    int spp_prog_interval = 32;
    std::function<void(const ks::RenderTarget2 &rt, int)> prog_interval_callback;

    bool ignore_light_occlusion = false;

    bool naive_sample_free_flight = false;
    bool point_light_nee = true;

    float clamp_indirect = 10.0f;
};

struct CPURendererThreadPayload;

struct CPURendererBase
{
    virtual ~CPURendererBase() = default;
    virtual void run(const CPURendererInput &in) = 0;
};

struct CPURenderer : public CPURendererBase
{
    void run(const CPURendererInput &in);
    std::pair<bool, ks::color3>
    trace_pt(const CPURendererInput &in, RayEx ray, CPURendererThreadPayload &pl, ks::PTRenderSampler &sampler,
             ks::color3 *albedo_out = nullptr) const; // pt over gaussians, using kd tree and correct sample
    ks::color3 next_event_estimate(const CPURendererInput &in, const FreeFlightSample &ff,
                                   const GaussianMaterial &material, const ks::vec3 &hit_pos, const ks::vec3 &wo,
                                   CPURendererThreadPayload &pl, ks::PTRenderSampler &sampler) const;
};

struct CPURendererExponential : public CPURendererBase
{
    void run(const CPURendererInput &in);

    std::pair<bool, ks::color3> trace_pt(const CPURendererInput &in, ks::Ray ray, ks::PTRenderSampler &sampler) const;
    ks::color3 next_event_estimate(const CPURendererInput &in, const GaussianMaterial &material,
                                   const ks::vec3 &hit_pos, const ks::vec3 &wo, ks::PTRenderSampler &sampler) const;
};

struct memory_buffer : public std::streambuf
{
    char *p_start{nullptr};
    char *p_end{nullptr};
    size_t size;

    memory_buffer(char const *first_elem, size_t size)
        : p_start(const_cast<char *>(first_elem)), p_end(p_start + size), size(size)
    {
        setg(p_start, p_start, p_end);
    }

    pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override
    {
        if (dir == std::ios_base::cur)
            gbump(static_cast<int>(off));
        else
            setg(p_start, (dir == std::ios_base::beg ? p_start : p_end) + off, p_end);
        return gptr() - p_start;
    }

    pos_type seekpos(pos_type pos, std::ios_base::openmode which) override
    {
        return seekoff(pos, std::ios_base::beg, which);
    }
};

struct memory_stream : virtual memory_buffer, public std::istream
{
    memory_stream(char const *first_elem, size_t size)
        : memory_buffer(first_elem, size), std::istream(static_cast<std::streambuf *>(this))
    {}
};
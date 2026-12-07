#include "gaussian_compress.h"
#include "ks/file_util.h"
#include "ks/log_util.h"
#include "ks/parallel.h"
#include "ks/principled_bsdf.h"
#include "ks/rng.h"
#include "ks/sphere_mapping.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <limits>

using namespace ks;

namespace
{

// ---------------------------------------------------------------------------
// Raw byte helpers (little-endian).
// ---------------------------------------------------------------------------
inline void write_u24(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
}
inline uint32_t read_u24(const uint8_t *p)
{
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}
inline void write_u32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
inline uint32_t read_u32(const uint8_t *p)
{
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void write_u16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
inline uint16_t read_u16(const uint8_t *p)
{
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline void write_f32(uint8_t *p, float v) { std::memcpy(p, &v, 4); }
inline float read_f32(const uint8_t *p)
{
    float v;
    std::memcpy(&v, p, 4);
    return v;
}

// ---------------------------------------------------------------------------
// Scalar quantization.
// ---------------------------------------------------------------------------
inline uint32_t quantize_unorm(float x, uint32_t levels_minus_1)
{
    x = std::clamp(x, 0.0f, 1.0f);
    return (uint32_t)std::lround(x * (float)levels_minus_1);
}
inline float dequantize_unorm(uint32_t q, uint32_t levels_minus_1)
{
    return (float)q / (float)levels_minus_1;
}

constexpr uint32_t U24_MAX = 0xFFFFFFu;

void pack_position(const vec3 &p, const AABB3 &aabb, uint8_t *out)
{
    vec3 ext = aabb.extents();
    for (int i = 0; i < 3; ++i) {
        float t = ext[i] > 0.0f ? (p[i] - aabb.min[i]) / ext[i] : 0.0f;
        write_u24(out + 3 * i, quantize_unorm(t, U24_MAX));
    }
}
vec3 unpack_position(const uint8_t *in, const AABB3 &aabb)
{
    vec3 p;
    for (int i = 0; i < 3; ++i) {
        float t = dequantize_unorm(read_u24(in + 3 * i), U24_MAX);
        p[i] = std::lerp(aabb.min[i], aabb.max[i], t);
    }
    return p;
}

// Smallest-three quaternion: 2-bit largest-component index + 3 x (9-bit
// magnitude + 1-bit sign). The largest component is reconstructed from the
// unit-norm constraint.
uint32_t pack_quat(quat q)
{
    float c[4] = {q.w(), q.x(), q.y(), q.z()};
    float n = std::sqrt(c[0] * c[0] + c[1] * c[1] + c[2] * c[2] + c[3] * c[3]);
    if (n > 0.0f)
        for (float &x : c)
            x /= n;
    int largest = 0;
    for (int i = 1; i < 4; ++i)
        if (std::abs(c[i]) > std::abs(c[largest]))
            largest = i;
    if (c[largest] < 0.0f)
        for (float &x : c)
            x = -x;
    const float scale = 0.70710678f; // 1/sqrt(2): bound on a non-largest component
    uint32_t packed = (uint32_t)largest;
    for (int i = 0; i < 4; ++i) {
        if (i == largest)
            continue;
        float v = c[i] / scale; // [-1, 1]
        uint32_t sign = v < 0.0f ? 1u : 0u;
        uint32_t mag = quantize_unorm(std::min(std::abs(v), 1.0f), 511);
        packed = (packed << 10) | (sign << 9) | mag;
    }
    return packed;
}
quat unpack_quat(uint32_t packed)
{
    int largest = (int)(packed >> 30);
    int order[3];
    int oi = 0;
    for (int i = 0; i < 4; ++i)
        if (i != largest)
            order[oi++] = i;
    const float scale = 0.70710678f;
    float c[4];
    float sumsq = 0.0f;
    for (int k = 2; k >= 0; --k) {
        uint32_t mag = packed & 0x1FFu;
        uint32_t sign = (packed >> 9) & 1u;
        packed >>= 10;
        float v = dequantize_unorm(mag, 511) * scale;
        if (sign)
            v = -v;
        c[order[k]] = v;
        sumsq += v * v;
    }
    c[largest] = std::sqrt(std::max(0.0f, 1.0f - sumsq));
    quat q;
    q.w() = c[0];
    q.x() = c[1];
    q.y() = c[2];
    q.z() = c[3];
    q.normalize();
    return q;
}

void pack_scale(const vec3 &s, float log_min, float log_max, uint8_t *out)
{
    float range = log_max - log_min;
    for (int i = 0; i < 3; ++i) {
        float ls = std::log(std::max(s[i], 1e-20f));
        float t = range > 0.0f ? (ls - log_min) / range : 0.0f;
        write_u16(out + 2 * i, (uint16_t)quantize_unorm(t, 65535));
    }
}
vec3 unpack_scale(const uint8_t *in, float log_min, float log_max)
{
    vec3 s;
    for (int i = 0; i < 3; ++i) {
        float ls = std::lerp(log_min, log_max, dequantize_unorm(read_u16(in + 2 * i), 65535));
        s[i] = std::exp(ls);
    }
    return s;
}

// Non-delta SGGX: reparameterize per the SGGX paper section 4.4.
void pack_sggx(const SGGX &sggx, float sigma_max, uint8_t *out)
{
    float sx = std::sqrt(std::max(sggx.S_xx, 0.0f));
    float sy = std::sqrt(std::max(sggx.S_yy, 0.0f));
    float sz = std::sqrt(std::max(sggx.S_zz, 0.0f));
    float inv_sm = sigma_max > 0.0f ? 1.0f / sigma_max : 0.0f;
    out[0] = (uint8_t)quantize_unorm(sx * inv_sm, 255);
    out[1] = (uint8_t)quantize_unorm(sy * inv_sm, 255);
    out[2] = (uint8_t)quantize_unorm(sz * inv_sm, 255);
    auto corr = [](float s_ij, float si, float sj) {
        float denom = si * sj;
        return denom > 1e-12f ? std::clamp(s_ij / denom, -1.0f, 1.0f) : 0.0f;
    };
    out[3] = (uint8_t)quantize_unorm(0.5f * (corr(sggx.S_xy, sx, sy) + 1.0f), 255);
    out[4] = (uint8_t)quantize_unorm(0.5f * (corr(sggx.S_xz, sx, sz) + 1.0f), 255);
    out[5] = (uint8_t)quantize_unorm(0.5f * (corr(sggx.S_yz, sy, sz) + 1.0f), 255);
}
SGGX unpack_sggx(const uint8_t *in, float sigma_max)
{
    float sx = dequantize_unorm(in[0], 255) * sigma_max;
    float sy = dequantize_unorm(in[1], 255) * sigma_max;
    float sz = dequantize_unorm(in[2], 255) * sigma_max;
    float rxy = dequantize_unorm(in[3], 255) * 2.0f - 1.0f;
    float rxz = dequantize_unorm(in[4], 255) * 2.0f - 1.0f;
    float ryz = dequantize_unorm(in[5], 255) * 2.0f - 1.0f;
    SGGX s;
    s.S_xx = sx * sx;
    s.S_yy = sy * sy;
    s.S_zz = sz * sz;
    s.S_xy = rxy * sx * sy;
    s.S_xz = rxz * sx * sz;
    s.S_yz = ryz * sy * sz;
    return s;
}

// Delta SGGX: the NDF is a single normal; store it octahedrally (area-preserving
// square map) at 24-bit per component.
void pack_delta_normal(const vec3 &n, uint8_t *out)
{
    vec2 uv = sph_map::sphere_to_square(n.normalized());
    write_u24(out + 0, quantize_unorm(uv.x(), U24_MAX));
    write_u24(out + 3, quantize_unorm(uv.y(), U24_MAX));
}
vec3 unpack_delta_normal(const uint8_t *in)
{
    float u = dequantize_unorm(read_u24(in + 0), U24_MAX);
    float v = dequantize_unorm(read_u24(in + 3), U24_MAX);
    return sph_map::square_to_sphere(vec2(u, v));
}

void pack_color(const color3 &c, uint8_t *out)
{
    for (int i = 0; i < 3; ++i)
        out[i] = (uint8_t)quantize_unorm(c[i], 255);
}
color3 unpack_color(const uint8_t *in)
{
    return color3(dequantize_unorm(in[0], 255), dequantize_unorm(in[1], 255), dequantize_unorm(in[2], 255));
}

// ---------------------------------------------------------------------------
// Lloyd k-means with k-means++ seeding over the 9-D closure vectors.
// Per-dimension standardization keeps distances balanced across attributes.
// ---------------------------------------------------------------------------
void kmeans(const std::vector<ClosureVec> &data, uint32_t K, uint32_t iters, std::vector<ClosureVec> &codebook,
            std::vector<uint32_t> &assignment)
{
    constexpr int D = ClosureVec::dim;
    const uint32_t N = (uint32_t)data.size();
    assignment.assign(N, 0);
    codebook.clear();
    if (N == 0)
        return;
    if (K >= N) {
        codebook = data;
        for (uint32_t i = 0; i < N; ++i)
            assignment[i] = i;
        return;
    }

    // Standardize.
    double mean[D] = {0}, var[D] = {0};
    for (const auto &p : data)
        for (int d = 0; d < D; ++d)
            mean[d] += p[d];
    for (int d = 0; d < D; ++d)
        mean[d] /= (double)N;
    for (const auto &p : data)
        for (int d = 0; d < D; ++d) {
            double e = p[d] - mean[d];
            var[d] += e * e;
        }
    float stdev[D];
    for (int d = 0; d < D; ++d) {
        stdev[d] = (float)std::sqrt(var[d] / (double)N);
        if (stdev[d] < 1e-8f)
            stdev[d] = 1.0f;
    }

    std::vector<std::array<float, D>> X(N);
    for (uint32_t i = 0; i < N; ++i)
        for (int d = 0; d < D; ++d)
            X[i][d] = (float)((data[i][d] - mean[d]) / stdev[d]);

    auto dist2 = [](const float *a, const float *b) {
        float s = 0.0f;
        for (int d = 0; d < D; ++d) {
            float e = a[d] - b[d];
            s += e * e;
        }
        return s;
    };

    std::vector<std::array<float, D>> C(K);
    RNG rng(0x9e3779b9u);
    C[0] = X[rng.next_u32() % N];
    std::vector<float> d2(N);
    for (uint32_t i = 0; i < N; ++i)
        d2[i] = dist2(X[i].data(), C[0].data());
    for (uint32_t k = 1; k < K; ++k) {
        double sum = 0.0;
        for (uint32_t i = 0; i < N; ++i)
            sum += d2[i];
        if (sum <= 0.0) {
            for (uint32_t k2 = k; k2 < K; ++k2)
                C[k2] = X[rng.next_u32() % N];
            break;
        }
        double target = rng.next_f64() * sum;
        double acc = 0.0;
        uint32_t pick = N - 1;
        for (uint32_t i = 0; i < N; ++i) {
            acc += d2[i];
            if (acc >= target) {
                pick = i;
                break;
            }
        }
        C[k] = X[pick];
        for (uint32_t i = 0; i < N; ++i)
            d2[i] = std::min(d2[i], dist2(X[i].data(), C[k].data()));
    }

    std::vector<std::array<double, D>> accum(K);
    std::vector<uint32_t> count(K);
    for (uint32_t it = 0; it < iters; ++it) {
        std::atomic<bool> changed{false};
        parallel_for(N, [&](uint32_t i) {
            uint32_t best = 0;
            float bd = std::numeric_limits<float>::max();
            for (uint32_t k = 0; k < K; ++k) {
                float dd = dist2(X[i].data(), C[k].data());
                if (dd < bd) {
                    bd = dd;
                    best = k;
                }
            }
            if (assignment[i] != best) {
                assignment[i] = best;
                changed.store(true, std::memory_order_relaxed);
            }
        });
        for (uint32_t k = 0; k < K; ++k) {
            accum[k].fill(0.0);
            count[k] = 0;
        }
        for (uint32_t i = 0; i < N; ++i) {
            uint32_t k = assignment[i];
            for (int d = 0; d < D; ++d)
                accum[k][d] += X[i][d];
            ++count[k];
        }
        for (uint32_t k = 0; k < K; ++k) {
            if (count[k] > 0) {
                for (int d = 0; d < D; ++d)
                    C[k][d] = (float)(accum[k][d] / (double)count[k]);
            } else {
                C[k] = X[rng.next_u32() % N];
            }
        }
        if (!changed.load() && it > 0)
            break;
    }
    // Final assignment after the last centroid update.
    parallel_for(N, [&](uint32_t i) {
        uint32_t best = 0;
        float bd = std::numeric_limits<float>::max();
        for (uint32_t k = 0; k < K; ++k) {
            float dd = dist2(X[i].data(), C[k].data());
            if (dd < bd) {
                bd = dd;
                best = k;
            }
        }
        assignment[i] = best;
    });

    codebook.resize(K);
    for (uint32_t k = 0; k < K; ++k)
        for (int d = 0; d < D; ++d)
            codebook[k][d] = (float)(C[k][d] * stdev[d] + mean[d]);
}

} // namespace

// ---------------------------------------------------------------------------
// CompressedGaussianStore decode.
// ---------------------------------------------------------------------------
Gaussian CompressedGaussianStore::decode_gaussian(uint32_t local) const
{
    ASSERT(local < num_records);
    const uint8_t *r = records.data() + (size_t)local * record_stride;
    vec3 mu = unpack_position(r + off_position, scene_aabb);
    quat q = unpack_quat(read_u32(r + off_rotation));
    vec3 scale = unpack_scale(r + off_scale, log_scale_min, log_scale_max);
    float intensity = read_f32(r + off_intensity);
    AlphaInterpType at = (r[off_flags] & FlagAlphaScale) ? AlphaInterpType::Scale : AlphaInterpType::Raw;
    return Gaussian(mu, q, scale, intensity, at);
}

GaussianMaterial CompressedGaussianStore::decode_material(uint32_t local) const
{
    ASSERT(local < num_records);
    const uint8_t *r = records.data() + (size_t)local * record_stride;
    uint8_t flags = r[off_flags];

    SGGX sggx;
    if (flags & FlagDeltaSGGX) {
        vec3 n = unpack_delta_normal(r + off_sggx);
        sggx.S_xx = n.x();
        sggx.S_xy = n.y();
        sggx.S_yy = n.z();
        sggx.S_xz = 0.0f;
        sggx.S_yz = 0.0f;
        sggx.S_zz = 0.0f;
    } else {
        sggx = unpack_sggx(r + off_sggx, sigma_max);
    }

    ks::PrincipledBSDF::Closure closure;
    closure.basecolor = unpack_color(r + off_basecolor);
    const ClosureVec &cv = codebook[r[off_closure]];
    closure.ax = cv[0];
    closure.ay = cv[1];
    closure.roughness = std::sqrt(0.5f * (cv[0] + cv[1]));
    closure.metallic = cv[2];
    closure.ior = cv[3];
    closure.specular_r0_mul = cv[4];
    closure.specular_trans = cv[5];
    closure.diffuse_trans = 0.0f;
    closure.diffuse_trans_fwd = 0.0f;
    closure.emissive = color3(cv[6], cv[7], cv[8]);
    closure.microfacet = &ks::ggx_adapter;

    GaussianMaterial m(sggx, closure);
    if (flags & FlagEmissive) {
        auto it = std::lower_bound(emissive_indices.begin(), emissive_indices.end(), local);
        m.light_index = (int)(it - emissive_indices.begin());
    } else {
        m.light_index = -1;
    }
    return m;
}

ks::AABB3 CompressedGaussianStore::gaussian_bound(uint32_t local) const { return decode_gaussian(local).bound; }

void CompressedGaussianStore::decode_raw(uint32_t local, vec3 &position, quat &rotation, vec3 &scale,
                                         float &intensity_scale, AlphaInterpType &alpha_type, bool &emissive) const
{
    ASSERT(local < num_records);
    const uint8_t *r = records.data() + (size_t)local * record_stride;
    position = unpack_position(r + off_position, scene_aabb);
    rotation = unpack_quat(read_u32(r + off_rotation));
    scale = unpack_scale(r + off_scale, log_scale_min, log_scale_max);
    intensity_scale = read_f32(r + off_intensity);
    alpha_type = (r[off_flags] & FlagAlphaScale) ? AlphaInterpType::Scale : AlphaInterpType::Raw;
    emissive = (r[off_flags] & FlagEmissive) != 0;
}

CompressedGaussianStore CompressedGaussianStore::read(const fs::path &path)
{
    BinaryReader reader(path);
    uint32_t m = reader.read<uint32_t>();
    ASSERT(m == magic, "Not a .gsrc file (bad magic).");
    uint32_t ver = reader.read<uint32_t>();
    ASSERT(ver == version, "Unsupported .gsrc version.");

    CompressedGaussianStore store;
    store.num_records = reader.read<uint32_t>();
    uint32_t codebook_count = reader.read<uint32_t>();
    uint32_t stride = reader.read<uint32_t>();
    ASSERT(stride == record_stride, "Unexpected .gsrc record stride.");
    store.position_bits = reader.read<uint32_t>();
    for (int i = 0; i < 3; ++i)
        store.scene_aabb.min[i] = reader.read<float>();
    for (int i = 0; i < 3; ++i)
        store.scene_aabb.max[i] = reader.read<float>();
    store.log_scale_min = reader.read<float>();
    store.log_scale_max = reader.read<float>();
    store.sigma_max = reader.read<float>();
    reader.read<uint32_t>(); // reserved

    store.codebook.resize(codebook_count);
    if (codebook_count > 0)
        reader.read_array(store.codebook.data(), codebook_count);
    store.records.resize((size_t)store.num_records * record_stride);
    if (!store.records.empty())
        reader.read_array(store.records.data(), store.records.size());

    for (uint32_t i = 0; i < store.num_records; ++i) {
        if (store.records[(size_t)i * record_stride + off_flags] & FlagEmissive)
            store.emissive_indices.push_back(i);
    }
    return store;
}

// ---------------------------------------------------------------------------
// Encoder.
// ---------------------------------------------------------------------------
void compress_gaussian_asset(const GaussianSceneAsset &src, const fs::path &out_path, uint32_t codebook_size)
{
    ASSERT(!src.has_compressed(), "compress_gaussian_asset expects an all-uncompressed asset.");
    uint32_t N = (uint32_t)src.gaussians.size();
    ASSERT(N > 0, "Cannot compress an empty scene.");
    ASSERT(src.decomposed.position.size() == N && src.decomposed.scale.size() == N &&
               src.decomposed.rotation.size() == N && src.materials.size() == N,
           "Source asset is missing decomposed parameters.");

    // 1. Quantization ranges.
    AABB3 aabb;
    for (uint32_t i = 0; i < N; ++i)
        aabb.expand(src.decomposed.position[i]);
    float log_min = std::numeric_limits<float>::max();
    float log_max = -std::numeric_limits<float>::max();
    for (uint32_t i = 0; i < N; ++i)
        for (int d = 0; d < 3; ++d) {
            float ls = std::log(std::max(src.decomposed.scale[i][d], 1e-20f));
            log_min = std::min(log_min, ls);
            log_max = std::max(log_max, ls);
        }
    if (!(log_min <= log_max))
        log_min = log_max = 0.0f;
    float sigma_max = 0.0f;
    for (uint32_t i = 0; i < N; ++i) {
        if (!src.materials[i].delta_ndf()) {
            const SGGX &s = src.materials[i].sggx;
            sigma_max = std::max(sigma_max, std::sqrt(std::max(s.S_xx, 0.0f)));
            sigma_max = std::max(sigma_max, std::sqrt(std::max(s.S_yy, 0.0f)));
            sigma_max = std::max(sigma_max, std::sqrt(std::max(s.S_zz, 0.0f)));
        }
    }
    if (sigma_max <= 0.0f)
        sigma_max = 1.0f;

    // 2. Closure codebook (vector quantization).
    std::vector<ClosureVec> closures(N);
    for (uint32_t i = 0; i < N; ++i) {
        const auto &c = src.materials[i].closure;
        closures[i] = ClosureVec{{c.ax, c.ay, c.metallic, c.ior, c.specular_r0_mul, c.specular_trans, c.emissive[0],
                                  c.emissive[1], c.emissive[2]}};
    }
    uint32_t K = std::min(std::min(codebook_size, N), 256u);
    std::vector<ClosureVec> codebook;
    std::vector<uint32_t> assign;
    kmeans(closures, K, 25, codebook, assign);
    ASSERT(codebook.size() <= 256);

    // 3. Records.
    std::vector<uint8_t> records((size_t)N * CompressedGaussianStore::record_stride);
    parallel_for(N, [&](uint32_t i) {
        uint8_t *r = records.data() + (size_t)i * CompressedGaussianStore::record_stride;
        using Store = CompressedGaussianStore;
        pack_position(src.decomposed.position[i], aabb, r + Store::off_position);
        quat q;
        q.w() = src.decomposed.rotation[i][0];
        q.x() = src.decomposed.rotation[i][1];
        q.y() = src.decomposed.rotation[i][2];
        q.z() = src.decomposed.rotation[i][3];
        write_u32(r + Store::off_rotation, pack_quat(q));
        pack_scale(src.decomposed.scale[i], log_min, log_max, r + Store::off_scale);
        write_f32(r + Store::off_intensity, src.gaussians[i].intensity_scale);
        uint8_t flags = 0;
        std::optional<vec3> delta = src.materials[i].delta_ndf();
        if (delta) {
            pack_delta_normal(*delta, r + Store::off_sggx);
            flags |= Store::FlagDeltaSGGX;
        } else {
            pack_sggx(src.materials[i].sggx, sigma_max, r + Store::off_sggx);
        }
        pack_color(src.materials[i].closure.basecolor, r + Store::off_basecolor);
        r[Store::off_closure] = (uint8_t)assign[i];
        if (src.gaussians[i].alpha_type == AlphaInterpType::Scale)
            flags |= Store::FlagAlphaScale;
        if (!src.materials[i].closure.emissive.cwiseMax(0.0f).isZero())
            flags |= Store::FlagEmissive;
        r[Store::off_flags] = flags;
    });

    // 4. Write the file.
    BinaryWriter w(out_path);
    w.write<uint32_t>(CompressedGaussianStore::magic);
    w.write<uint32_t>(CompressedGaussianStore::version);
    w.write<uint32_t>(N);
    w.write<uint32_t>((uint32_t)codebook.size());
    w.write<uint32_t>(CompressedGaussianStore::record_stride);
    w.write<uint32_t>(24u); // position_bits
    for (int i = 0; i < 3; ++i)
        w.write<float>(aabb.min[i]);
    for (int i = 0; i < 3; ++i)
        w.write<float>(aabb.max[i]);
    w.write<float>(log_min);
    w.write<float>(log_max);
    w.write<float>(sigma_max);
    w.write<uint32_t>(0u); // reserved
    w.write_array(codebook.data(), codebook.size());
    w.write_array(records.data(), records.size());
}

// ---------------------------------------------------------------------------
// GaussianSceneAsset multi-model accessors (uncompressed pool + compressed
// segments). Defined here so the full CompressedGaussianStore is visible.
// ---------------------------------------------------------------------------
GaussianSceneAsset::GaussianSceneAsset() = default;
GaussianSceneAsset::~GaussianSceneAsset() = default;

uint32_t GaussianSceneAsset::num_gaussians() const
{
    uint32_t n = (uint32_t)gaussians.size();
    for (const auto &seg : compressed_segments)
        n += seg.store->size();
    return n;
}

namespace
{
// Decode a Gaussian from a compressed segment, applying the segment's instancing
// transform (if any). Routed through decode_raw so the transform hits the
// un-baked params before the Gaussian ctor bakes RS/RSinv/bound/normal.
Gaussian decode_gaussian_xform(const CompressedSegment &seg, uint32_t local)
{
    if (!seg.transform)
        return seg.store->decode_gaussian(local);
    vec3 mu, scale;
    quat rot;
    float intensity;
    AlphaInterpType alpha_type;
    bool emissive;
    seg.store->decode_raw(local, mu, rot, scale, intensity, alpha_type, emissive);
    apply_similarity_to_params(*seg.transform, seg.xform_decomp, mu, rot, scale);
    return Gaussian(mu, rot, scale, intensity, alpha_type);
}

// Decode a material from a compressed segment, rotating the SGGX NDF by the
// segment's transform. basecolor/closure/emissive are transform-invariant.
GaussianMaterial decode_material_xform(const CompressedSegment &seg, uint32_t local)
{
    GaussianMaterial m = seg.store->decode_material(local);
    if (seg.transform)
        apply_similarity_to_sggx(*seg.transform, seg.xform_decomp, m.sggx);
    return m;
}
} // namespace

const CompressedSegment &GaussianSceneAsset::find_segment(uint32_t g) const
{
    // Segments are appended in monotonically increasing global_offset order, so
    // upper_bound finds the first segment starting strictly after g; the segment
    // before it owns g. O(log n) on the decode hot path.
    ASSERT(g >= (uint32_t)gaussians.size());
    auto it = std::upper_bound(compressed_segments.begin(), compressed_segments.end(), g,
                               [](uint32_t v, const CompressedSegment &s) { return v < s.global_offset; });
    ASSERT(it != compressed_segments.begin());
    --it;
    ASSERT(g < it->global_offset + it->store->size(), "Gaussian index out of range.");
    return *it;
}

Gaussian GaussianSceneAsset::decode_gaussian(uint32_t g) const
{
    if (g < gaussians.size())
        return gaussians[g];
    const CompressedSegment &seg = find_segment(g);
    return decode_gaussian_xform(seg, g - seg.global_offset);
}

GaussianMaterial GaussianSceneAsset::decode_material(uint32_t g) const
{
    if (g < gaussians.size())
        return materials[g];
    const CompressedSegment &seg = find_segment(g);
    GaussianMaterial m = decode_material_xform(seg, g - seg.global_offset);
    if (m.light_index >= 0)
        m.light_index += (int)seg.light_base;
    return m;
}

ks::AABB3 GaussianSceneAsset::gaussian_bound(uint32_t g) const
{
    if (g < gaussians.size())
        return gaussians[g].bound;
    const CompressedSegment &seg = find_segment(g);
    return decode_gaussian_xform(seg, g - seg.global_offset).bound;
}

// ---------------------------------------------------------------------------
// compress_scene config task.
// ---------------------------------------------------------------------------
void compress_scene(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id)
{
    const GaussianSceneAsset *asset = args.asset_table().get<GaussianSceneAsset>(args.load_string("scene"));
    std::string output_name = args.load_string("output_name", std::string("compressed.gsrc"));
    uint32_t codebook_size = (uint32_t)args.load_integer("codebook_size", 256);
    fs::path out_path = task_dir / output_name;

    ASSERT(!asset->has_compressed(), "compress_scene expects an all-uncompressed source scene.");
    uint32_t N = (uint32_t)asset->gaussians.size();
    // Uncompressed gsr ply stores 29 fp32 attributes per Gaussian.
    size_t src_bytes = (size_t)N * 29 * sizeof(float);

    auto t0 = std::chrono::steady_clock::now();
    compress_gaussian_asset(*asset, out_path, codebook_size);
    auto t1 = std::chrono::steady_clock::now();

    size_t out_bytes = (size_t)fs::file_size(out_path);
    get_default_logger().info("[compress_scene] {} gaussians: {} -> {} bytes ({:.2f}x) in {:.2f} s", N, src_bytes,
                              out_bytes, (double)src_bytes / (double)std::max<size_t>(out_bytes, 1),
                              std::chrono::duration<float>(t1 - t0).count());

    // Round-trip sanity check on a handful of Gaussians.
    CompressedGaussianStore store = CompressedGaussianStore::read(out_path);
    ASSERT(store.size() == N, "Round-trip gaussian count mismatch.");
    float extent = store.scene_aabb.extents().norm();
    // Decode every Gaussian and material and measure per-attribute error.
    // decode_gaussian/decode_material also run the Gaussian/GaussianMaterial
    // constructors, which assert finiteness.
    float max_pos_err = 0.0f, max_int_rel = 0.0f, max_scale_rel = 0.0f, max_rot_err = 0.0f;
    float max_basecolor_err = 0.0f, max_closure_err = 0.0f, max_sggx_err = 0.0f;
    double sum_closure_err = 0.0;
    for (uint32_t i = 0; i < N; ++i) {
        Gaussian dg = store.decode_gaussian(i);
        GaussianMaterial dm = store.decode_material(i);
        vec3 dpos, dscale;
        quat drot;
        float dint;
        AlphaInterpType dat;
        bool dem;
        store.decode_raw(i, dpos, drot, dscale, dint, dat, dem);

        const Gaussian &sg = asset->gaussians[i];
        const GaussianMaterial &sm = asset->materials[i];
        const vec3 &sscale = asset->decomposed.scale[i];

        max_pos_err = std::max(max_pos_err, (dg.mu - sg.mu).norm());
        max_int_rel = std::max(max_int_rel, std::abs(dg.intensity_scale - sg.intensity_scale) /
                                                std::max(std::abs(sg.intensity_scale), 1e-6f));
        for (int d = 0; d < 3; ++d)
            max_scale_rel = std::max(max_scale_rel,
                                     std::abs(dscale[d] - sscale[d]) / std::max(std::abs(sscale[d]), 1e-8f));
        const std::array<float, 4> &srot = asset->decomposed.rotation[i]; // {w,x,y,z}
        float dotq = drot.w() * srot[0] + drot.x() * srot[1] + drot.y() * srot[2] + drot.z() * srot[3];
        max_rot_err = std::max(max_rot_err, 1.0f - std::abs(dotq));
        max_basecolor_err =
            std::max(max_basecolor_err, (dm.closure.basecolor - sm.closure.basecolor).cwiseAbs().maxCoeff());
        float ce = std::abs(dm.closure.ax - sm.closure.ax);
        ce = std::max(ce, std::abs(dm.closure.ay - sm.closure.ay));
        ce = std::max(ce, std::abs(dm.closure.metallic - sm.closure.metallic));
        ce = std::max(ce, std::abs(dm.closure.ior - sm.closure.ior));
        ce = std::max(ce, std::abs(dm.closure.specular_r0_mul - sm.closure.specular_r0_mul));
        ce = std::max(ce, std::abs(dm.closure.specular_trans - sm.closure.specular_trans));
        ce = std::max(ce, (dm.closure.emissive - sm.closure.emissive).cwiseAbs().maxCoeff());
        max_closure_err = std::max(max_closure_err, ce);
        sum_closure_err += ce;
        float se = std::abs(dm.sggx.S_xx - sm.sggx.S_xx);
        se = std::max(se, std::abs(dm.sggx.S_xy - sm.sggx.S_xy));
        se = std::max(se, std::abs(dm.sggx.S_yy - sm.sggx.S_yy));
        se = std::max(se, std::abs(dm.sggx.S_xz - sm.sggx.S_xz));
        se = std::max(se, std::abs(dm.sggx.S_yz - sm.sggx.S_yz));
        se = std::max(se, std::abs(dm.sggx.S_zz - sm.sggx.S_zz));
        max_sggx_err = std::max(max_sggx_err, se);
    }
    get_default_logger().info("[compress_scene] round-trip: pos {:.3e} (extent {:.3e})  intensity_rel {:.3e}  "
                              "scale_rel {:.3e}  rot {:.3e}",
                              max_pos_err, extent, max_int_rel, max_scale_rel, max_rot_err);
    get_default_logger().info("[compress_scene] round-trip: basecolor {:.3e}  closure max {:.3e} mean {:.3e}  "
                              "sggx {:.3e}",
                              max_basecolor_err, max_closure_err, sum_closure_err / std::max<uint32_t>(N, 1),
                              max_sggx_err);
    ASSERT(max_pos_err <= 1e-3f * std::max(extent, 1e-6f), "Round-trip position error too large.");
}

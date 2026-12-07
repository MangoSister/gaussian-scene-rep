#pragma once
#include "gaussian.h"

// -----------------------------------------------------------------------------
// Compressed GSR asset format (.gsrc)
//
// A little-endian binary container that stores a single Gaussian model with
// reduced precision: scalar quantization for geometry/SGGX and vector
// quantization (a k-means codebook) for the redundant BSDF closure parameters.
//
// The format is purely fixed-stride records + a small codebook table, so it
// supports random access and is decoded on the fly during CPU rendering. No
// entropy coding (that would break random access).
// -----------------------------------------------------------------------------

// One k-means codebook entry: the 9-D BSDF closure vector
// {ax, ay, metallic, ior, specular_r0_mul, specular_trans, emissive_rgb}.
struct ClosureVec
{
    static constexpr int dim = 9;
    float v[dim];

    float &operator[](int i) { return v[i]; }
    float operator[](int i) const { return v[i]; }
};

struct CompressedGaussianStore
{
    // Per-Gaussian record layout (34 bytes, fixed stride):
    //   position  [0..8]   : 3 x 24-bit unsigned, AABB-relative
    //   rotation  [9..12]  : smallest-three quaternion (uint32)
    //   scale     [13..18] : 3 x 16-bit log
    //   intensity [19..22] : 32-bit float (unnormalized, very wide range -> exact)
    //   sggx      [23..28] : non-delta reparam (6 x u8) or delta normal (octahedral)
    //   basecolor [29..31] : 3 x 8-bit
    //   closure   [32]     : codebook index (u8)
    //   flags     [33]     : bit0 delta-SGGX, bit1 alpha_type (Raw/Scale), bit2 emissive
    static constexpr uint32_t off_position = 0;
    static constexpr uint32_t off_rotation = 9;
    static constexpr uint32_t off_scale = 13;
    static constexpr uint32_t off_intensity = 19;
    static constexpr uint32_t off_sggx = 23;
    static constexpr uint32_t off_basecolor = 29;
    static constexpr uint32_t off_closure = 32;
    static constexpr uint32_t off_flags = 33;
    static constexpr uint32_t record_stride = 34;
    static constexpr uint32_t magic = 0x43525347u; // 'G','S','R','C'
    static constexpr uint32_t version = 1;

    enum RecordFlag : uint8_t
    {
        FlagDeltaSGGX = 1u << 0,
        FlagAlphaScale = 1u << 1, // set => AlphaInterpType::Scale, clear => Raw
        FlagEmissive = 1u << 2,
    };

    // Header-derived ranges (kept resident).
    ks::AABB3 scene_aabb;
    float log_scale_min = 0.0f, log_scale_max = 0.0f;
    float sigma_max = 1.0f;
    uint32_t position_bits = 24;
    uint32_t num_records = 0;

    std::vector<ClosureVec> codebook;   // <= 256 entries
    std::vector<uint8_t> records;       // num_records * record_stride
    // Sorted local indices of emissive Gaussians (built at load time).
    std::vector<uint32_t> emissive_indices;

    uint32_t size() const { return num_records; }

    // On-the-fly decode (random access).
    Gaussian decode_gaussian(uint32_t local) const;
    // light_index is set to the local emissive rank (or -1); the owning
    // GaussianSceneAsset patches it to a global index.
    GaussianMaterial decode_material(uint32_t local) const;
    ks::AABB3 gaussian_bound(uint32_t local) const;

    // Decode the raw (un-baked) parameters — used to rebuild lights and to
    // round-trip back to .ply.
    void decode_raw(uint32_t local, ks::vec3 &position, ks::quat &rotation, ks::vec3 &scale, float &intensity_scale,
                    AlphaInterpType &alpha_type, bool &emissive) const;

    static CompressedGaussianStore read(const fs::path &path);
};

// Encode an all-uncompressed asset into a .gsrc file at out_path.
void compress_gaussian_asset(const GaussianSceneAsset &src, const fs::path &out_path, uint32_t codebook_size = 256);

// Config task: load a gaussian_scene asset and write a .gsrc.
void compress_scene(const ks::ConfigArgs &args, const fs::path &task_dir, int task_id);

#pragma once
#include <cstdint>

// Offline OptiX AOV denoiser for the non-interactive render paths
// (render_cpu / render_gpu). Owns an OptiX device context + CUDA device
// buffers; create once per render, reuse across frames, denoise the final
// image via a simple host round-trip (host -> device -> denoise -> host).
//
// All host buffers are tightly-packed FLOAT4 RGBA, row-major,
// width*height*4 floats.
struct OfflineDenoiser
{
    OfflineDenoiser() = default;
    ~OfflineDenoiser();
    OfflineDenoiser(const OfflineDenoiser &) = delete;
    OfflineDenoiser &operator=(const OfflineDenoiser &) = delete;

    // Create OptiX context + AOV denoiser sized width x height.
    // guide_albedo enables the albedo guide layer. Returns false on failure.
    bool init(uint32_t width, uint32_t height, bool guide_albedo);

    // Denoise one image. host_color / host_denoised: width*height*4 floats
    // (must be distinct buffers). host_albedo: width*height*4 floats, or
    // nullptr. Returns false on failure.
    bool denoise(const float *host_color, const float *host_albedo, float *host_denoised);

    void shutdown();

  private:
    struct Impl;
    Impl *impl = nullptr;
};

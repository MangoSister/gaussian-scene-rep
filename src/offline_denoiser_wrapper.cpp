#include "offline_denoiser_wrapper.h"
#include "gpu_runtime.h"

#include "optix_denoiser.h" // multi-TU safe (inline methods; table defined in optix_function_table.cpp)
#include "ks/cuda/api_error.h"

#include <cstdio>

namespace
{
void offline_optix_log_cb(unsigned int level, const char *tag, const char *message, void * /*cbdata*/)
{
    if (level < 4) {
        fprintf(stderr, "[OfflineDenoiser][OptiX][%u][%s]: %s\n", level, tag ? tag : "", message ? message : "");
    }
}
} // namespace

struct OfflineDenoiser::Impl
{
    Impl() : denoiser(&offline_optix_log_cb, nullptr) {}

    OptixDeviceContext ctx = nullptr;
    OptiXDenoiser denoiser;
    uint32_t width = 0;
    uint32_t height = 0;
    bool guide_albedo = false;
    bool denoiser_inited = false;

    OptixImage2D color_in{};
    OptixImage2D albedo_in{};
    OptixImage2D color_out{};
};

OfflineDenoiser::~OfflineDenoiser() { shutdown(); }

bool OfflineDenoiser::init(uint32_t width, uint32_t height, bool guide_albedo)
{
    if (impl) {
        shutdown();
    }
    // CPU-only configs (e.g. render_cpu with denoise = true) initialize CUDA lazily here.
    gsr::require_cuda();
    impl = new Impl();
    impl->width = width;
    impl->height = height;
    impl->guide_albedo = guide_albedo;

    if (optixInit() != OPTIX_SUCCESS) {
        fprintf(stderr, "[OfflineDenoiser] optixInit failed\n");
        return false;
    }

    OptixDeviceContextOptions co = {};
    co.logCallbackFunction = &offline_optix_log_cb;
    co.logCallbackLevel = 4;
    // nullptr CUDA context => adopt the current context established by init_cuda().
    if (optixDeviceContextCreate(nullptr, &co, &impl->ctx) != OPTIX_SUCCESS) {
        fprintf(stderr, "[OfflineDenoiser] optixDeviceContextCreate failed\n");
        return false;
    }

    impl->color_in = createOptixImage2D(width, height, OPTIX_PIXEL_FORMAT_FLOAT4);
    impl->color_out = createOptixImage2D(width, height, OPTIX_PIXEL_FORMAT_FLOAT4);
    if (guide_albedo) {
        impl->albedo_in = createOptixImage2D(width, height, OPTIX_PIXEL_FORMAT_FLOAT4);
    }

    if (!impl->denoiser.init(impl->ctx, CUstream(0), width, height, /*tileWidth*/ 0, /*tileHeight*/ 0,
                             /*upscale2x*/ false, /*guideAlbedo*/ guide_albedo, /*guideNormal*/ false,
                             /*temporal*/ false, /*denoiseAlpha*/ false)) {
        fprintf(stderr, "[OfflineDenoiser] OptiXDenoiser::init failed\n");
        return false;
    }
    impl->denoiser_inited = true;
    return true;
}

bool OfflineDenoiser::denoise(const float *host_color, const float *host_albedo, float *host_denoised)
{
    if (!impl || !impl->denoiser_inited) {
        return false;
    }
    const size_t bytes = (size_t)impl->width * (size_t)impl->height * 4 * sizeof(float);

    cuda_check(cudaMemcpy((void *)impl->color_in.data, host_color, bytes, cudaMemcpyHostToDevice));

    OptiXDenoiser::InputData indata;
    indata.color = impl->color_in;
    indata.albedo = {};
    indata.normal = {};
    indata.flow = {};
    indata.flowtrust = {};
    if (impl->guide_albedo) {
        if (host_albedo) {
            cuda_check(cudaMemcpy((void *)impl->albedo_in.data, host_albedo, bytes, cudaMemcpyHostToDevice));
        } else {
            // Denoiser was created with the albedo guide enabled; feed a zero
            // albedo rather than a dangling image.
            cuda_check(cudaMemset((void *)impl->albedo_in.data, 0, bytes));
        }
        indata.albedo = impl->albedo_in;
    }

    OptiXDenoiser::OutputData outdata;
    outdata.color = impl->color_out;

    if (!impl->denoiser.denoise(outdata, indata, CUstream(0))) {
        fprintf(stderr, "[OfflineDenoiser] OptiXDenoiser::denoise failed\n");
        return false;
    }

    cuda_check(cudaStreamSynchronize(0));
    cuda_check(cudaMemcpy(host_denoised, (void *)impl->color_out.data, bytes, cudaMemcpyDeviceToHost));
    return true;
}

void OfflineDenoiser::shutdown()
{
    if (!impl) {
        return;
    }
    if (impl->denoiser_inited) {
        impl->denoiser.exit();
    }
    freeOptixImage2D(impl->color_in);
    freeOptixImage2D(impl->albedo_in);
    freeOptixImage2D(impl->color_out);
    if (impl->ctx) {
        optixDeviceContextDestroy(impl->ctx);
    }
    delete impl;
    impl = nullptr;
}

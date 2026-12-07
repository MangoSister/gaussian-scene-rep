// Single definition site for the OptiX function table (g_optixFunctionTable).
// This symbol must be defined in exactly one translation unit; every other TU
// that uses OptiX includes <optix_stubs.h> (via optix_denoiser.h), which only
// declares it `extern`.
#include <optix_function_table_definition.h>

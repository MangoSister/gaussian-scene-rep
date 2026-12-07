#pragma once
#include "config.h"
#include "maths.h"
#include <cmath>
#include <memory>

namespace ks
{

// Both grades curve luminance (Rec.709) and scale RGB by the ratio. This
// preserves hue and roughly preserves saturation while being cheap.
inline float rec709_luma(const color3 &c) { return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2]; }

// Scene-linear pre-tonemap shadow lift.
// L' = L + lift * exp(-L / scale). Lift is additive at black and decays in highlights,
// so saturated pixels (e.g. neon) pass through essentially unchanged.
struct PreGrade
{
    PreGrade(float shadow_lift, float shadow_scale)
        : shadow_lift(shadow_lift), shadow_scale(std::max(shadow_scale, 1e-4f))
    {}

    color3 operator()(color3 c) const
    {
        if (shadow_lift == 0.0f)
            return c;
        float L = rec709_luma(c);
        float L_new = L + shadow_lift * std::exp(-L / shadow_scale);
        if (L < 1e-6f)
            return color3::Constant(L_new);
        return c * (L_new / L);
    }

    float shadow_lift;
    float shadow_scale;
};

// Display-linear post-tonemap Lift/Gamma/Gain (in DaVinci order: lift, then gamma, then gain).
// Applied to luma; chroma reattached via ratio.
struct PostGrade
{
    PostGrade(float lift, float gamma, float gain)
        : lift(lift), gamma(std::max(gamma, 1e-4f)), gain(gain)
    {}

    color3 operator()(color3 c) const
    {
        if (lift == 0.0f && gamma == 1.0f && gain == 1.0f)
            return c;
        float L = rec709_luma(c);
        float L2 = lift + (1.0f - lift) * L;
        L2 = std::pow(std::max(L2, 0.0f), 1.0f / gamma);
        L2 *= gain;
        if (L < 1e-6f)
            return color3::Constant(L2);
        return c * (L2 / L);
    }

    float lift;
    float gamma;
    float gain;
};

inline std::unique_ptr<PreGrade> create_pre_grade(const ConfigArgs &args)
{
    return std::make_unique<PreGrade>(args.load_float("shadow_lift", 0.0f),
                                      args.load_float("shadow_scale", 0.1f));
}

inline std::unique_ptr<PostGrade> create_post_grade(const ConfigArgs &args)
{
    return std::make_unique<PostGrade>(args.load_float("lift", 0.0f),
                                       args.load_float("gamma", 1.0f),
                                       args.load_float("gain", 1.0f));
}

} // namespace ks

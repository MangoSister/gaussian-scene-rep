#pragma once
// -----------------------------------------------------------------------------
// Throwaway instrumentation for measuring CPU render hot-path cycles.
//
// Header-only RDTSC timers + counters, gated by GSR_RENDER_PROFILE. Sits next to
// gaussian_decode_stats.h and follows the same convention. Each scope adds two
// rdtsc reads + one add + one inc — negligible vs the work in any of the timed
// functions (ray_integral, view_scale_factor, intersect_ellipsoid, etc).
//
// To enable: configure with -DGSR_RENDER_PROFILE=1 (or set in CMake). Default 0.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

#ifndef GSR_RENDER_PROFILE
#define GSR_RENDER_PROFILE 0
#endif

#if GSR_RENDER_PROFILE

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif

enum ProfileSection : int
{
    PS_RAY_INTEGRAL = 0,    // Gaussian::ray_integral<true> (leaf, double-precision math)
    PS_VIEW_SCALE_FACTOR,   // Gaussian::view_scale_factor (alpha=scale only)
    PS_INTERSECT_ELLIPSOID, // Gaussian::intersect_ellipsoid
    PS_GAUSSIAN_EVAL,       // Gaussian::eval<true> (Newton iters inside solve_ambiguous)
    PS_MATERIAL_EVAL,       // GaussianMaterial::eval (NEE shading)
    PS_MATERIAL_SAMPLE,     // GaussianMaterial::sample (bounce direction)
    PS_TOTAL,               // Whole renderer->run lambda body — denominator
    PS_COUNT
};

inline const char *profile_section_name(int s)
{
    static const char *names[PS_COUNT] = {
        "ray_integral",   "view_scale_factor", "intersect_ellipsoid", "Gaussian::eval",
        "material::eval", "material::sample",  "TOTAL render",
    };
    return names[s];
}

struct RenderProfileTLS
{
    uint64_t cycles[PS_COUNT] = {};
    uint64_t calls[PS_COUNT] = {};
    // Extras
    uint64_t eval_tr_calls = 0;          // top-level eval_tr invocations
    uint64_t eval_tr_full_walks = 0;     // ones that did NOT early-exit
    uint64_t eval_tr_early_exit = 0;     // tr<=0 termination
    uint64_t eval_tr_rr_kill = 0;        // russian-roulette kill
    uint64_t free_flight_calls = 0;      // sample_free_flight invocations
    uint64_t free_flight_hits = 0;       // sample_free_flight that returned a hit
    uint64_t solve_ambiguous_calls = 0;  // newton_bisection invocations
    uint64_t newton_iter_total = 0;      // total iters across all newton_bisection calls
    uint64_t ambiguous_leaves = 0;       // multi-prim ambiguous leaf events
    uint64_t multi_prim_leaves = 0;      // multi-prim (non-ambig OR ambig) leaf events
    uint64_t near_degenerate_decoded = 0;// (set at decode_gaussian time when condition>thresh)
    uint64_t aabb_tests = 0;             // per-prim AABB pre-filter invocations (leaf loop)
    uint64_t aabb_passes = 0;            // AABB pre-filter returned true (-> ellipsoid test runs)
};

inline std::mutex &profile_mutex()
{
    static std::mutex m;
    return m;
}
inline std::vector<RenderProfileTLS *> &profile_registry()
{
    static std::vector<RenderProfileTLS *> r;
    return r;
}

inline thread_local RenderProfileTLS tls_profile;
inline thread_local bool tls_profile_registered = false;

inline RenderProfileTLS &profile_tls()
{
    if (!tls_profile_registered) {
        std::lock_guard<std::mutex> lk(profile_mutex());
        profile_registry().push_back(&tls_profile);
        tls_profile_registered = true;
    }
    return tls_profile;
}

struct ProfileScope
{
    int section;
    uint64_t start;
    explicit ProfileScope(int s) : section(s), start(__rdtsc()) {}
    ~ProfileScope()
    {
        uint64_t end = __rdtsc();
        RenderProfileTLS &t = profile_tls();
        t.cycles[section] += end - start;
        t.calls[section] += 1;
    }
};

#define GSR_PROFILE_CONCAT_INNER(a, b) a##b
#define GSR_PROFILE_CONCAT(a, b) GSR_PROFILE_CONCAT_INNER(a, b)
#define GSR_PROFILE_SCOPE(section) ProfileScope GSR_PROFILE_CONCAT(_gsr_ps_, __LINE__)(section)
#define GSR_PROFILE_COUNT(field) (profile_tls().field += 1)
#define GSR_PROFILE_ADD(field, n) (profile_tls().field += (uint64_t)(n))

inline void render_profile_reset()
{
    std::lock_guard<std::mutex> lk(profile_mutex());
    for (RenderProfileTLS *t : profile_registry()) {
        for (int i = 0; i < PS_COUNT; ++i) {
            t->cycles[i] = 0;
            t->calls[i] = 0;
        }
        t->eval_tr_calls = t->eval_tr_full_walks = t->eval_tr_early_exit = t->eval_tr_rr_kill = 0;
        t->free_flight_calls = t->free_flight_hits = 0;
        t->solve_ambiguous_calls = t->newton_iter_total = 0;
        t->ambiguous_leaves = t->multi_prim_leaves = 0;
        t->near_degenerate_decoded = 0;
    }
}

inline void render_profile_report(const char *tag)
{
    std::lock_guard<std::mutex> lk(profile_mutex());
    uint64_t cycles[PS_COUNT] = {};
    uint64_t calls[PS_COUNT] = {};
    uint64_t eval_tr_calls = 0, eval_tr_full = 0, eval_tr_early = 0, eval_tr_rr = 0;
    uint64_t ff_calls = 0, ff_hits = 0;
    uint64_t sa_calls = 0, sa_iters = 0;
    uint64_t amb_leaves = 0, multi_leaves = 0;
    uint64_t near_deg = 0;
    uint64_t aabb_tests = 0, aabb_passes = 0;
    for (const RenderProfileTLS *t : profile_registry()) {
        for (int i = 0; i < PS_COUNT; ++i) {
            cycles[i] += t->cycles[i];
            calls[i] += t->calls[i];
        }
        eval_tr_calls += t->eval_tr_calls;
        eval_tr_full += t->eval_tr_full_walks;
        eval_tr_early += t->eval_tr_early_exit;
        eval_tr_rr += t->eval_tr_rr_kill;
        ff_calls += t->free_flight_calls;
        ff_hits += t->free_flight_hits;
        sa_calls += t->solve_ambiguous_calls;
        sa_iters += t->newton_iter_total;
        amb_leaves += t->ambiguous_leaves;
        multi_leaves += t->multi_prim_leaves;
        near_deg += t->near_degenerate_decoded;
        aabb_tests += t->aabb_tests;
        aabb_passes += t->aabb_passes;
    }

    std::printf("[render_profile] %s\n", tag);
    uint64_t total_cycles = cycles[PS_TOTAL];
    if (total_cycles == 0) {
        std::printf("  (no TOTAL cycles recorded — instrumentation may not be on the hot path)\n");
        std::fflush(stdout);
        return;
    }
    std::printf("  Section                  cycles (×1e9)   %% of TOTAL    calls         cycles/call\n");
    for (int i = 0; i < PS_COUNT; ++i) {
        double bil = (double)cycles[i] / 1e9;
        double pct = 100.0 * (double)cycles[i] / (double)total_cycles;
        double cpc = calls[i] ? (double)cycles[i] / (double)calls[i] : 0.0;
        std::printf("  %-22s %12.3f   %8.2f%%   %12llu   %10.1f\n", profile_section_name(i), bil, pct,
                    (unsigned long long)calls[i], cpc);
    }
    std::printf("  --- counters ---\n");
    std::printf("  sample_free_flight calls    : %llu (hits: %llu = %.1f%%)\n",
                (unsigned long long)ff_calls, (unsigned long long)ff_hits,
                ff_calls ? 100.0 * (double)ff_hits / (double)ff_calls : 0.0);
    std::printf("  eval_tr calls               : %llu\n", (unsigned long long)eval_tr_calls);
    std::printf("    early-exit (tr<=0)        : %llu (%.1f%%)\n", (unsigned long long)eval_tr_early,
                eval_tr_calls ? 100.0 * (double)eval_tr_early / (double)eval_tr_calls : 0.0);
    std::printf("    RR kill                   : %llu (%.1f%%)\n", (unsigned long long)eval_tr_rr,
                eval_tr_calls ? 100.0 * (double)eval_tr_rr / (double)eval_tr_calls : 0.0);
    std::printf("    full traversal            : %llu (%.1f%%)\n", (unsigned long long)eval_tr_full,
                eval_tr_calls ? 100.0 * (double)eval_tr_full / (double)eval_tr_calls : 0.0);
    std::printf("  solve_ambiguous calls       : %llu (avg %.2f Newton iters each)\n",
                (unsigned long long)sa_calls,
                sa_calls ? (double)sa_iters / (double)sa_calls : 0.0);
    std::printf("  multi-prim leaves           : %llu (ambiguous subset: %llu = %.1f%%)\n",
                (unsigned long long)multi_leaves, (unsigned long long)amb_leaves,
                multi_leaves ? 100.0 * (double)amb_leaves / (double)multi_leaves : 0.0);
    std::printf("  near-degenerate decoded     : %llu\n", (unsigned long long)near_deg);
    std::printf("  AABB pre-filter tests       : %llu  (%llu passed, %.1f%% pass-rate)\n",
                (unsigned long long)aabb_tests, (unsigned long long)aabb_passes,
                aabb_tests ? 100.0 * (double)aabb_passes / (double)aabb_tests : 0.0);
    std::fflush(stdout);
}

#else // GSR_RENDER_PROFILE == 0

#define GSR_PROFILE_SCOPE(section) ((void)0)
#define GSR_PROFILE_COUNT(field) ((void)0)
#define GSR_PROFILE_ADD(field, n) ((void)0)
inline void render_profile_reset() {}
inline void render_profile_report(const char *) {}

#endif

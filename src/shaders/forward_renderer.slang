implementing gsr;

import "../ks/gpu/shaders/ks";

enum ExtendedLightFlagBits : int
{
    Gaussian = (1 << 3),
}

struct GSRLightParser : ILightParser
{
    override static ILight get_light(LightSystemGlobal global, int index)
    {
        LightHeader h = global.headers[index];
        if ((bool)(h.flag & (ExtendedLightFlagBits::Gaussian))) {
            int offset = h.ext;
            float3 mu = global.ext_buf.LoadByteOffset<float3>(offset);
            offset += sizeof(float3);
            float3x3 M = global.ext_buf.LoadByteOffset<float3x3>(offset);
            offset += sizeof(float3x3);
            float3x3 Minv = global.ext_buf.LoadByteOffset<float3x3>(offset);
            offset += sizeof(float3x3);
            float3x3 L = global.ext_buf.LoadByteOffset<float3x3>(offset);
            offset += sizeof(float3x3);
            float3x3 RSinv = global.ext_buf.LoadByteOffset<float3x3>(offset);
            offset += sizeof(float3x3);
            float surface_area = global.ext_buf.LoadByteOffset<float>(offset);
            offset += sizeof(float);
            float3 Le = global.ext_buf.LoadByteOffset<float3>(offset);
            offset += sizeof(float3);
            uint32_t prim_id = global.ext_buf.LoadByteOffset<uint32_t>(offset);

            return GaussianLight(mu, M, Minv, L, RSinv, surface_area, Le, prim_id);
        } else {
            return default_get_light(global, index);
            // TODO: Call ILightParser::get_light(global, index) triggers Slang internal error...
        }
    }
}

float3 random_color(uint seed)
{
    float3 c;
    uint j = lcg(seed);
    c.x = (float)j / (float)0xFFFFFFFFu;
    j = lcg(j);
    c.y = (float)j / (float)0xFFFFFFFFu;
    j = lcg(j);
    c.z = (float)j / (float)0xFFFFFFFFu;
    return c;
}

struct GaussianSceneHit
{
    __init(float t0_, float t1_, uint32_t prim_id_)
    {
        t0 = t0_;
        t1 = t1_;
        prim_id = prim_id_;
    }

    __init()
    {
        t0 = float.maxValue;
        t1 = -float.maxValue;
        prim_id = (uint32_t)(~0);
    }

    bool valid() { return prim_id != (uint32_t)(~0); }

    float t0;
    float t1;
    uint32_t prim_id;
}

struct IntersectOpaqueClosest : KdTreeTraverseCallback2
{
    uint32_t closest;
    float closest_thit;
    //
    uint32_t prev_prim_id;
    Gaussian *primitives;

    __init(Gaussian *prims)
    {
        this.closest = (uint32_t)(~0);
        this.closest_thit = float.maxValue;
        this.prev_prim_id = (uint32_t)(~0);
        this.primitives = prims;
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            // Check one primitive inside leaf node
            if (let thit = intersect_ellipsoid(p, ray_node)) {
                if (!prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
                    return false;
                }
            }
        }

        return final_callback();
    }

    [mutating]
    bool prim_callback(GaussianSceneHit hit, Gaussian p)
    {
        if (hit.t0 < closest_thit) {
            closest_thit = hit.t0;
            closest = hit.prim_id;
        }
        return true;
    }

    [mutating]
    bool final_callback() { return true; }
}

struct SweeplineEventQueue
{
    static const int max_prims = 16;
    static const int max_events = 2 * max_prims;

    // not sorted
    GaussianSceneHit candidates[max_prims];
    // will be sorted
    float pos[max_events];
    SweeplineEventMark mark[max_events];
    private int count;

    __init()
    {
        candidates = {};
        pos = {};
        mark = {};
        count = 0;
    }

    int n_prims() { return count; }

    int n_events() { return 2 * count; }

    [mutating]
    void add(GaussianSceneHit hit)
    {
        candidates[count] = hit;

        pos[2 * count + 0] = hit.t0;
        mark[2 * count + 0] = SweeplineEventMark(true, (uint8_t)count);
        pos[2 * count + 1] = hit.t1;
        mark[2 * count + 1] = SweeplineEventMark(false, (uint8_t)count);
        ++count;
    }

    bool full() { return count == max_prims; }

    [mutating]
    void clear() { count = 0; }
}

struct SweeplineEventMark
{
    uint8_t pack;

    __init(bool begin, uint8_t cand_idx) { this.pack = ((uint8_t)begin << 7) | cand_idx; }

    bool is_begin() { return (bool)(pack >> 7); }

    uint8_t cand_idx() { return (uint8_t)(pack & 0x7F); }
}

struct SweeplineInflightMask
{
    static const uint32_t max_size = SweeplineEventQueue::max_prims;

    private uint32_t bits;

    __init() { bits = 0; }

    [mutating]
    void clear() { bits = 0; }
    bool empty() { return bits == 0; }

    [mutating]
    void set(int cand_idx) { bits |= (1 << cand_idx); }
    [mutating]
    void erase(int cand_idx) { bits &= (~(1 << cand_idx)); }
    __subscript(int cand_idx)->bool
    {
        get { return bool((bits >> cand_idx) & 1); }
    }

    uint32_t size() { return countbits(bits); }
}

struct FreeFlightExpDecomp : KdTreeTraverseCallback2
{
    float3 ray_origin;
    float3 ray_dir;
    //
    RNG rng;
    float sample_t;
    GaussianSceneHit sample_hit;
    //
    uint32_t prev_prim_id;
    Gaussian *primitives;

    __init(Gaussian *prims, float3 ro, float3 rd, RNG rng, uint32_t prev)
    {
        this.primitives = prims;
        this.ray_origin = ro;
        this.ray_dir = rd;
        this.rng = rng;
        //
        this.sample_t = float.maxValue;
        //
        this.prev_prim_id = prev;
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            // Check one primitive inside leaf node
            if (let thit = intersect_ellipsoid(p, ray_node)) {
                if (!prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
                    return false;
                }
            }
        }

        return final_callback();
    }

    [mutating]
    bool prim_callback(GaussianSceneHit hit, Gaussian p)
    {
        if (hit.prim_id == prev_prim_id) {
            return true;
        }
        if (sample_t <= hit.t0) {
            return true;
        }
        RayDesc r;
        r.Origin = ray_origin;
        r.Direction = ray_dir;
        r.TMin = hit.t0;
        r.TMax = hit.t1;
        // printf("gpu prim id %u\n", hit.prim_id);
        // printf("gpu ray o (%f, %f, %f) (%u, %u, %u)\n", r.Origin.x, r.Origin.y, r.Origin.z,
        //        bit_cast<uint32_t>(r.Origin.x), bit_cast<uint32_t>(r.Origin.y), bit_cast<uint32_t>(r.Origin.z));
        // printf("gpu ray d (%f, %f, %f) (%u, %u, %u)\n", r.Direction.x, r.Direction.y, r.Direction.z,
        //        bit_cast<uint32_t>(r.Direction.x), bit_cast<uint32_t>(r.Direction.y),
        //        bit_cast<uint32_t>(r.Direction.z));

        float u_cdf = rng.next();
        float cdf_seg = 0.0f;
        if (p.alpha_type == AlphaInterpType::Raw) {
            cdf_seg = 1.0f - exp(-ray_integral(p, r));
        } else if (p.alpha_type == AlphaInterpType::Scale) {
            cdf_seg = ray_integral_scaled(p, r);
        }
        if (u_cdf < cdf_seg) {
            // same as 1 - u_cdf but avoid rounding to 1.
            float thit_curr = 0.0f;
            if (p.alpha_type == AlphaInterpType::Raw) {
                thit_curr = invert_ray_integral(p, r, -log(u_cdf));
            } else if (p.alpha_type == AlphaInterpType::Scale) {
                thit_curr = invert_ray_integral_scaled(p, r, u_cdf);
                // float expo = -std::log(1 - u_cdf);
                // thit_curr = p.invert_ray_integral_scaled(r, expo);
            }
            if (thit_curr < sample_t) {
                sample_t = thit_curr;
                sample_hit = hit;
            }
        }
        return true;
    }

    [mutating]
    bool final_callback() { return sample_t == float.maxValue; }
}

struct EvalTrExp : KdTreeTraverseCallback2
{
    float3 ray_origin;
    float3 ray_dir;
    //
    float tr;
    RNG rng;
    //
    uint32_t prev_prim_id;
    Gaussian *primitives;

    __init(Gaussian *prims, float3 ro, float3 rd, RNG rng, uint32_t prev)
    {
        this.primitives = prims;
        this.ray_origin = ro;
        this.ray_dir = rd;
        this.rng = rng;
        //
        this.tr = 1.0f;
        //
        this.prev_prim_id = prev;
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            // Check one primitive inside leaf node
            if (let thit = intersect_ellipsoid(p, ray_node)) {
                if (!prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
                    return false;
                }
            }
        }

        return final_callback();
    }

    [mutating]
    bool prim_callback(GaussianSceneHit hit, Gaussian p)
    {
        if (hit.prim_id == prev_prim_id) {
            return true;
        }
        RayDesc r;
        r.Origin = ray_origin;
        r.Direction = ray_dir;
        r.TMin = hit.t0;
        r.TMax = hit.t1;

        float tr_curr = 0.0f;
        if (p.alpha_type == AlphaInterpType::Raw) {
            tr_curr = exp(-ray_integral(p, r));
        } else if (p.alpha_type == AlphaInterpType::Scale) {
            tr_curr = 1.0f - ray_integral_scaled(p, r);
        }

        tr *= tr_curr;

        if (tr <= 0.0f) {
            return false;
        }

        // Russian roulette.
        // if (rng) {
        static const float rr_threshold = 0.1f;
        if (tr < rr_threshold) {
            static const float q = 0.75f;
            if (rng.next() < q) {
                tr = 0.0f;
            } else {
                tr /= (1.0f - q);
            }
        }
        // }
        return tr > 0.0f;
    }

    // [mutating]
    bool final_callback() { return true; }
}

interface NewtonBisectionFunc
{
    // value, deriv
    Tuple<float, float> eval(float x);
}

float newton_bisection<F>(float x0, float x1, F f, int max_iter, float xeps = 1e-6f, float feps = 1e-4f)
    where F : NewtonBisectionFunc
{
    // Check function endpoints for roots
    // thread_monitor_check(x0 < x1);
    float fx0 = f.eval(x0)._0, fx1 = f.eval(x1)._0;
    if (abs(fx0) < feps)
        return x0;
    if (abs(fx1) < feps)
        return x1;
    bool start_is_negative = fx0 < 0;

    // Set initial midpoint using linear approximation of _f_
    float x_mid = x0 + (x1 - x0) * -fx0 / (fx1 - fx0);

    float fx_best_abs = float.maxValue;
    float x_best = x_mid;

    for (; max_iter >= 0; --max_iter) {
        // Fall back to bisection if _xMid_ is out of bounds
        if (!(x0 < x_mid && x_mid < x1)) {
            x_mid = (x0 + x1) / 2;
        }

        // Evaluate function and narrow bracket range _[x0, x1]_
        Tuple<float, float> fx_mid = f.eval(x_mid);
        // thread_monitor_check(std::isfinite(fx_mid.first) && std::isfinite(fx_mid.second));
        if (start_is_negative == (fx_mid._0 < 0)) {
            x0 = x_mid;
        } else {
            x1 = x_mid;
        }

        // Stop the iteration if converged
        float fx_mid_abs = abs(fx_mid._0);
        if ((x1 - x0) < xeps || fx_mid_abs < feps) {
            return x_mid;
        }

        if (fx_mid_abs < fx_best_abs) {
            fx_best_abs = fx_mid_abs;
            x_best = x_mid;
        }

        // Perform a Newton step
        x_mid -= fx_mid._0 / fx_mid._1;
    }
    return x_best;
}
/*
    auto f = [&](float t) -> std::pair<float, float> {
        float value = 0.0f;
        float deriv = 0.0f;
        vec3 x = ray(t);
        for (uint32_t inflight_cand_idx : inflight) {
            uint32_t inflight_prim_id = candidates[inflight_cand_idx].first.prim_id;
            const Gaussian &p = primitives[inflight_prim_id];

            if (p.alpha_type == AlphaInterpType::Raw) {
                float pr = 0.5f * p.ray_integral<true>(Ray(ray.origin, ray.dir, ray.tmin, t));
                value += pr;
                deriv += 0.5f * p.eval<true>(x);
            } else if (p.alpha_type == AlphaInterpType::Scale) {
                float pr = p.ray_integral_scaled(Ray(ray.origin, ray.dir, ray.tmin, t));
                value += pr;
                deriv += p.eval_scaled(x, ray.dir);
            } else {
                ASSERT(false, "Invalid alpha interpolation type.");
                std::abort();
            }
        }
        value -= y;
        return {value, deriv};
    };
*/

struct SolveAmbiguousSegmentFunc : NewtonBisectionFunc
{
    RayDesc ray;
    Gaussian *primitives;
    SweeplineEventQueue eq;
    SweeplineInflightMask inflight;
    float y;

    Tuple<float, float> eval(float t)
    {
        float value = 0.0f;
        float deriv = 0.0f;
        float3 x = fma(ray.Direction, t, ray.Origin);
        RayDesc r = RayDesc(ray.Origin, ray.TMin, ray.Direction, t);
        for (uint32_t j = 0; j < inflight.max_size; ++j) {
            if (inflight[j]) {
                uint32_t inflight_prim_id = eq.candidates[j].prim_id;
                Gaussian p = primitives[inflight_prim_id];
                if (p.alpha_type == AlphaInterpType::Raw) {
                    float pr = 0.5f * ray_integral(p, r);
                    value += pr;
                    deriv += 0.5f * eval(p, x);
                } else if (p.alpha_type == AlphaInterpType::Scale) {
                    float pr = ray_integral_scaled(p, r);
                    value += pr;
                    deriv += eval_scaled(p, x, ray.Direction);
                }
                // else {
                //     ASSERT(false, "Invalid alpha interpolation type.");
                //     std::abort();
                // }
            }
        }
        value -= y;
        return makeTuple(value, deriv);
    }
}

struct FreeFlightLinear : KdTreeTraverseCallback2
{
    float3 ray_origin;
    float3 ray_dir;
    //
    Gaussian *primitives;
    RNG rng;
    float u_cdf;
    float u_seg;
    float cdf;
    float pr_node_sum;
    GaussianSceneHit sample;
    SweeplineEventQueue eq;
    //
    uint32_t prev_prim_id;

    __init(float3 ro, float3 rd, Gaussian *prims, RNG r, uint32_t prev)
    {
        this.ray_origin = ro;
        this.ray_dir = rd;
        this.primitives = prims;
        this.rng = r;
        this.u_cdf = this.rng.next();
        this.u_seg = this.rng.next();
        this.cdf = 0.0f;
        //
        this.pr_node_sum = 0.0f;
        //
        this.prev_prim_id = prev;
    }

    [mutating]
    void node_cleanup()
    {
        pr_node_sum = 0.0f;
        eq.clear();
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            // Check one primitive inside leaf node
            if (let thit = intersect_ellipsoid(p, ray_node)) {
                if (!prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
                    return false;
                }
            }
        }

        return final_callback();
    }

    [mutating]
    bool prim_callback(GaussianSceneHit hit, Gaussian p)
    {
        if (hit.prim_id == prev_prim_id) {
            return true;
        }
        if (eq.full()) {
            return true;
        }
        RayDesc r;
        r.Origin = ray_origin;
        r.Direction = ray_dir;
        r.TMin = hit.t0;
        r.TMax = hit.t1;

        float pr_unsat = compute_linear_cdf(p, r);

        eq.add(hit);
        pr_node_sum += pr_unsat;
        // Sample this if not ambiguous.
        if (u_cdf < cdf + pr_node_sum) {
            sample = hit;
        }
        return true;
    }

    [mutating]
    bool final_callback()
    {
        bool ambiguous = cdf + pr_node_sum > 1.0f;
        if (!ambiguous || eq.n_prims() <= 1) {
            // Exit 1: sampled a non-ambiguous leaf node.
            // Or Exit 3: didn't sample.
            if (!sample.valid()) {
                cdf += pr_node_sum;
            }
            node_cleanup();
            return !sample.valid();
        }
        // Reset sample.
        sample = GaussianSceneHit();
        // Sort events for line sweeping.
        sorting_network(eq.pos, eq.mark, eq.n_events());
        // Line sweeping for ambiguous intersections.
        SweeplineInflightMask inflight;
        float tprev = eq.pos[0];
        for (int event_idx = 0; event_idx < eq.n_events(); ++event_idx) {
            float tcurr = eq.pos[event_idx];
            SweeplineEventMark mark = eq.mark[event_idx];
            // Skip the first event and all coincident events
            if ((tprev != tcurr) && !inflight.empty()) {
                float cdf_before_seg = cdf;
                for (uint32_t j = 0; j < inflight.max_size; ++j) {
                    if (inflight[j]) {
                        uint32_t inflight_prim_id = eq.candidates[j].prim_id;
                        Gaussian p = primitives[inflight_prim_id];
                        RayDesc r = RayDesc(ray_origin, tprev, ray_dir, tcurr);
                        float pr = compute_linear_cdf(p, r);
                        if (!sample.valid() && u_cdf < cdf + pr) {
                            sample = eq.candidates[j];
                        }
                        cdf += pr;
                    }
                }
                uint32_t inflight_size = inflight.size();
                if (inflight_size == 1 || cdf <= 1.0f) {
                    // Exit 2a: sampled a ambiguous leaf node but a non-ambiguous segment (could be
                    // single, could be multiple).
                    // Or keep going.
                    if (sample.valid()) {
                        node_cleanup();
                        return false;
                    }
                } else {
                    // cdf will be > 1. Must terminate in this branch.
                    cdf = cdf_before_seg;
                    // Reset sample.
                    sample = GaussianSceneHit();
                    float tsat = tprev;
                    if (tcurr > tprev) {
                        SolveAmbiguousSegmentFunc f = SolveAmbiguousSegmentFunc(
                            RayDesc(ray_origin, tprev, ray_dir, tcurr), primitives, eq, inflight, u_cdf - cdf);
                        static const int max_iter = 10;
                        tsat = newton_bisection(tprev, tcurr, f, max_iter);
                    }
                    float cdf_seg = lerp(cdf, u_cdf, u_seg);
                    uint32_t count = 0;
                    for (uint32_t j = 0; j < inflight.max_size; ++j) {
                        if (inflight[j]) {
                            uint32_t inflight_prim_id = eq.candidates[j].prim_id;
                            Gaussian p = primitives[inflight_prim_id];
                            RayDesc r = RayDesc(ray_origin, tprev, ray_dir, tsat);
                            float pr = compute_linear_cdf(p, r);
                            if (count == inflight_size - 1 || cdf_seg < cdf + pr) {
                                sample = eq.candidates[j];
                                // Exit 2b: sampled an ambiguous multi-primitive leaf node and an ambiguous
                                // multi-segment.
                                node_cleanup();
                                return false;
                            }
                            cdf += pr;
                            ++count;
                        }
                    }
                    // Should never be here.
                }
            }
            if (mark.is_begin()) {
                inflight.set(mark.cand_idx());
            } else {
                inflight.erase(mark.cand_idx());
            }
            tprev = tcurr;
        }

        // Exit 3: didn't sample anything.
        node_cleanup();
        return true;
    }
}

struct SolveAmbiguousBinFunc<G> : NewtonBisectionFunc
    where G : GaussianInterface
{
    RayDesc ray_bin;
    G *primitives;
    uint32_t *kd_tree_storage;
    int node_offset;
    int node_n_prims;
    float y;

    __init(RayDesc ray_bin_, G *prims, uint32_t *kd_tree_storage_, int node_offset_, int node_n_prims_, float y_)
    {
        this.ray_bin = ray_bin_;
        this.primitives = prims;
        this.kd_tree_storage = kd_tree_storage_;
        this.node_offset = node_offset_;
        this.node_n_prims = node_n_prims_;
        this.y = y_;
    }

    Tuple<float, float> eval(float t)
    {
        float value = 0.0f;
        float deriv = 0.0f;
        float3 x = fma(ray_bin.Direction, t, ray_bin.Origin);
        // TODO
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = kd_tree_storage[node_offset + (i + 1)];
            G p = primitives[prim_id];
            if (let thit = intersect_ellipsoid(p, ray_bin)) {
                if (t > thit[0]) {
                    RayDesc r = RayDesc(ray_bin.Origin, thit[0], ray_bin.Direction, min(t, thit[1]));
                    if (p.alpha_type == AlphaInterpType::Raw) {
                        float pr = 0.5f * ray_integral(p, r);
                        value += pr;
                        if (t < thit[1]) {
                            deriv += 0.5f * eval(p, x);
                        }
                    } else if (p.alpha_type == AlphaInterpType::Scale) {
                        float pr = ray_integral_scaled(p, r);
                        value += pr;
                        if (t < thit[1]) {
                            deriv += eval_scaled(p, x, ray_bin.Direction);
                        }
                    }
                }
            }
        }

        value -= y;
        return makeTuple(value, deriv);
    }
}

// TODO: consider cache intersections as bits?
struct FreeFlightLinearBinned : KdTreeTraverseCallback2
{
    float3 ray_origin;
    float3 ray_dir;
    //
    Gaussian *primitives;

    RNG rng;
    float u_cdf;
    float u_seg;
    float cdf;
    GaussianSceneHit sample;
    //
    float pr_node_sum;
    static const int n_bins = 16;
    uint16_t bins_count[n_bins];
    float bins_pr[n_bins];
    //
    uint32_t prev_prim_id;

    __init(float3 ro, float3 rd, Gaussian *prims, RNG r, uint32_t prev)
    {
        this.ray_origin = ro;
        this.ray_dir = rd;
        this.primitives = prims;
        this.rng = r;
        this.u_cdf = this.rng.next();
        this.u_seg = this.rng.next();
        this.cdf = 0.0f;
        this.prev_prim_id = prev;

        pr_node_sum = 0.0f;
        for (int b = 0; b < n_bins; ++b) {
            bins_count[b] = 0;
            bins_pr[b] = 0.0f;
        }
    }

    [mutating]
    void reset()
    {
        pr_node_sum = 0.0f;
        for (int b = 0; b < n_bins; ++b) {
            bins_count[b] = 0;
            bins_pr[b] = 0.0f;
        }
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        reset();

        float node_t0 = ray_node.TMin;
        float node_t1 = ray_node.TMax;

        // First traversal
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            if (prim_id == prev_prim_id) {
                continue;
            }
            // Check one primitive inside leaf node
            RayDesc ray = RayDesc(ray_origin, node_t0, ray_dir, node_t1);
            if (let thit = intersect_ellipsoid(p, ray)) {
                GaussianRayIntegralHelper helper = prepare_ray_integral_switch(p, ray_origin, ray_dir);

                float pr_unsat = compute_linear_cdf(p, thit[0], thit[1], helper);
                pr_node_sum += pr_unsat;
                // Sample this if not ambiguous.
                if (!sample.valid() && u_cdf < cdf + pr_node_sum) {
                    sample = GaussianSceneHit(thit[0], thit[1], prim_id);
                }

                int b0 = clamp((int)floor((thit[0] - node_t0) / (node_t1 - node_t0) * n_bins), 0, n_bins - 1);
                int b1 = clamp((int)floor((thit[1] - node_t0) / (node_t1 - node_t0) * n_bins), 0, n_bins - 1);
                for (int b = b0; b <= b1; ++b) {
                    ++bins_count[b];

                    float bin_t0 = lerp(node_t0, node_t1, (float)b / (float)n_bins);
                    float bin_t1 = lerp(node_t0, node_t1, (float)(b + 1) / (float)n_bins);
                    bins_pr[b] += compute_linear_cdf(p, bin_t0, bin_t1, helper);
                }
            }
        }

        // Check ambiguity
        if (cdf + pr_node_sum <= 1.0f || node_n_prims <= 1) {
            // Exit 1: sampled a non-ambiguous leaf node.
            // Or Exit 3: didn't sample.
            if (!sample.valid()) {
                cdf += pr_node_sum;
            }
            return !sample.valid();
        }

        // Reset sample.
        sample = GaussianSceneHit();

        // Ambiguous. Sampling must terminate.
        // Locate ambiguous bin.
        float pr_test = 0.0f;
        int amb_bin;
        float amb_y = 0.0f;
        for (amb_bin = 0; amb_bin < n_bins; ++amb_bin) {
            if (u_cdf < cdf + pr_test + bins_pr[amb_bin]) {
                amb_y = u_cdf - (cdf + pr_test);
                break;
            }
            pr_test += bins_pr[amb_bin];
        }
        // Must find a bin.
        cdf += pr_test;

        float bin_t0 = lerp(node_t0, node_t1, (float)amb_bin / (float)n_bins);
        float bin_t1 = lerp(node_t0, node_t1, (float)(amb_bin + 1) / (float)n_bins);
        RayDesc ray_bin = RayDesc(ray_origin, bin_t0, ray_dir, bin_t1);

        if (bins_count[amb_bin] == 1 || cdf + bins_pr[amb_bin] <= 1.0f) {
            // Exit 2a: sampled a ambiguous leaf node but a non-ambiguous segment (could be
            // single, could be multiple).
            for (int i = 0; i < node_n_prims; ++i) {
                uint32_t prim_id = node_storage[node_offset + (i + 1)];
                Gaussian p = primitives[prim_id];
                if (let thit = intersect_ellipsoid(p, ray_bin)) {
                    float pr = compute_linear_cdf(p, ray_bin);
                    if (u_cdf < cdf + pr) {
                        sample = GaussianSceneHit(thit[0], thit[1], prim_id);
                        return false;
                    }
                    cdf += pr;
                }
            }
            // Should never be here.
            return false;
        }
        // Solve the ambiguous bin.
        SolveAmbiguousBinFunc<Gaussian> f =
            SolveAmbiguousBinFunc<Gaussian>(ray_bin, primitives, node_storage, node_offset, node_n_prims, amb_y);
        static const int max_iter = 10;
        float tsat = newton_bisection(bin_t0, bin_t1, f, max_iter);
        // Second traversal to reroll.

        float cdf_seg = lerp(cdf, u_cdf, u_seg);
        uint32_t count = 0;
        ray_bin.TMax = tsat;
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            if (let thit = intersect_ellipsoid(p, ray_bin)) {
                float pr = compute_linear_cdf(p, ray_bin);
                if (count == bins_count[amb_bin] - 1 || cdf_seg < cdf + pr) {
                    sample = GaussianSceneHit(thit[0], thit[1], prim_id);
                    // Exit 2b: sampled an ambiguous multi-primitive leaf node and an ambiguous
                    // multi-segment.
                    return false;
                }
                cdf += pr;
            }
        }
        // Should never be here.
        return false;
    }
}

struct EvalTrLinear : KdTreeTraverseCallback2
{
    float3 ray_origin;
    float3 ray_dir;
    //
    float tr;
    RNG rng;
    //
    uint32_t prev_prim_id;
    Gaussian *primitives;

    __init(Gaussian *prims, float3 ro, float3 rd, RNG rng, uint32_t prev)
    {
        this.primitives = prims;
        this.ray_origin = ro;
        this.ray_dir = rd;
        this.rng = rng;
        //
        this.tr = 1.0f;
        //
        this.prev_prim_id = prev;
    }

    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node)
    {
        for (int i = 0; i < node_n_prims; ++i) {
            uint32_t prim_id = node_storage[node_offset + (i + 1)];
            Gaussian p = primitives[prim_id];
            // Check one primitive inside leaf node
            if (let thit = intersect_ellipsoid(p, ray_node)) {
                if (!prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
                    return false;
                }
            }
        }

        return final_callback();
    }

    [mutating]
    bool prim_callback(GaussianSceneHit hit, Gaussian p)
    {
        if (hit.prim_id == prev_prim_id) {
            return true;
        }
        RayDesc r = RayDesc(ray_origin, hit.t0, ray_dir, hit.t1);
        tr -= compute_linear_cdf(p, r);

        if (tr <= 0.0f) {
            return false;
        }
        // Russian roulette.
        // if (rng) {
        static const float rr_threshold = 0.1f;
        if (tr < rr_threshold) {
            static const float q = 0.75f;
            if (rng.next() < q) {
                tr = 0.0f;
            } else {
                tr /= (1.0f - q);
            }
        }
        // }
        return tr > 0.0f;
    }

    // [mutating]
    bool final_callback() { return true; }
}

struct GaussianScene
{
    KdTreeAccel accel;
    Gaussian *primitives;

    uint32_t ray_intersect_opaque_closest(RayDesc ray)
    {
        IntersectOpaqueClosest fn = IntersectOpaqueClosest(primitives);
        accel.intersect_all(ray, fn);
        return fn.closest;
    }

    GaussianSceneHit sample_free_flight_exp_decomp(RayDesc ray, uint32_t prev_prim_id, inout PTRenderSampler sampler)
    {
        FreeFlightExpDecomp fn = FreeFlightExpDecomp(primitives, ray.Origin, ray.Direction, sampler.rng, prev_prim_id);
        accel.intersect_all(ray, fn);
        // fn advanced its own copy of the RNG; copy it back.
        sampler.rng = fn.rng;
        return fn.sample_hit;
    }

    float eval_tr_exp(RayDesc ray, uint32_t prev_prim_id, inout PTRenderSampler sampler)
    {
        EvalTrExp fn = EvalTrExp(primitives, ray.Origin, ray.Direction, sampler.rng, prev_prim_id);
        accel.intersect_all(ray, fn);
        // fn advanced its own copy of the RNG; copy it back.
        sampler.rng = fn.rng;
        return max(fn.tr, 0.0f);
    }

    GaussianSceneHit sample_free_flight_linear(RayDesc ray, uint32_t prev_prim_id, inout PTRenderSampler sampler)
    {
        FreeFlightLinearBinned fn =
            FreeFlightLinearBinned(ray.Origin, ray.Direction, primitives, sampler.rng, prev_prim_id);
        accel.intersect_all(ray, fn);
        // fn advanced its own copy of the RNG; copy it back.
        sampler.rng = fn.rng;
        // TODO: temporary quick fix.
        if (fn.sample.valid()) {
            Gaussian p = primitives[fn.sample.prim_id];
            if (let thit = intersect_ellipsoid(p, ray)) {
                // ASSERT(hit);
                fn.sample.t0 = thit[0];
                fn.sample.t1 = thit[1];
            }
        }
        return fn.sample;
    }

    float eval_tr_linear(RayDesc ray, uint32_t prev_prim_id, inout PTRenderSampler sampler)
    {
        EvalTrLinear fn = EvalTrLinear(primitives, ray.Origin, ray.Direction, sampler.rng, prev_prim_id);
        accel.intersect_all(ray, fn);
        // fn advanced its own copy of the RNG; copy it back.
        sampler.rng = fn.rng;
        return max(fn.tr, 0.0f);
    }
}

struct ForwardRendererParams
{
    // Uniforms
    PerspectiveCamera camera;
    uint bounces;
    uint full_render_width;
    uint full_render_height;
    uint crop_start_x;
    uint crop_start_y;
    uint crop_width;
    uint crop_height;
    uint spp;
    uint spp_interval_start;
    uint spp_interval_end;
    uint rng_seed;
    float clamp_indirect;       // 10.0
    float bounce_offset;        // 0.0, 0.01
    int ignore_light_occlusion; // false
    int include_background;     // true
    float3 backdrop;
    int output_denoise_aux; // false
    //
};

struct NEESample
{
    __init()
    {
        Ld = float3(0.0f);
        beta = float3(0.0f);
        wi = float3(0.0f);
        pdf_wi = 0.0f;
    }

    float3 Ld;
    float3 beta;
    float3 wi;
    float pdf_wi;
}

float3 next_event_estimate(GaussianSceneHit hit, float3 hit_pos, float3 wo, Gaussian p, GaussianMaterial material,
                           inout PTRenderSampler sampler, GaussianScene *scene, LightSystem light_system,
                           float bounce_offset, bool ignore_light_occlusion)
{
    float pr_light;
    ILight light = light_system.sample<GSRLightParser>(sampler.rng.next(), pr_light);
    bool delta_light = light.delta();

    // float3 wi;
    // float wi_dist;
    // float pdf_wi_light;
    float2 u_light = sampler.rng.next2d();
    // float3 Le_beta = light->sample(hit_pos, u_light, wi, wi_dist, pdf_wi_light);
    LightSample s = light.sample(hit_pos, u_light, light_system);

    float3 beta_nee = float3(0.0f);
    if (!is_zero(s.Le_beta)) {
        float3 fp = material.eval_simple(wo, s.wi, sampler.rng.next2d());
        float pdf_wi_phase = material.mis_pdf(wo, s.wi);
        if (!is_zero(fp)) {
            RayDesc tr_ray = RayDesc(hit_pos, bounce_offset, s.wi, s.wi_dist);
            // float tr = ignore_light_occlusion ? 1.0f : scene.eval_tr_exp(tr_ray, hit.prim_id, sampler);
            float tr = ignore_light_occlusion ? 1.0f : scene.eval_tr_linear(tr_ray, hit.prim_id, sampler);

            float mis_weight = 1.0f;
            if (!delta_light) {
                mis_weight = power_heur<2>(s.pdf_wi * pr_light, pdf_wi_phase);
            }
            beta_nee = tr * s.Le_beta * fp * mis_weight / pr_light;
            // thread_monitor_check(beta_nee.allFinite());
        }
    }

    return beta_nee;
}

// (old * spp_interval_start + new ) / spp_interval_end
void linear_accumulate_rt(RWTexture2D render_target, uint2 pixel, float3 pixel_value, uint32_t spp_interval_start,
                          uint32_t spp_interval_end)
{
    pixel_value *= (1.0f / (float)spp_interval_end);
    if (spp_interval_start > 0) {
        float3 old_pixel_value = render_target[pixel].rgb;
        pixel_value += old_pixel_value * (float)spp_interval_start / (float)spp_interval_end;
    }
    render_target[pixel] = float4(pixel_value, 1.0);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void forward_renderer_megakernel(uint3 thread_idx: SV_DispatchThreadID, //
                                 uniform ForwardRendererParams *params, uniform GaussianScene *scene,
                                 uniform GaussianMaterial *materials, uniform LightSystem light_system,
                                 uniform RWTexture2D render_target, uniform RWTexture2D denoise_aux_albedo_target)
{
    uint bounces = params.bounces;
    uint full_render_width = params.full_render_width;
    uint full_render_height = params.full_render_height;
    uint crop_start_x = params.crop_start_x;
    uint crop_start_y = params.crop_start_y;
    uint crop_width = params.crop_width;
    uint crop_height = params.crop_height;
    uint spp = params.spp;
    uint spp_interval_start = params.spp_interval_start;
    uint spp_interval_end = params.spp_interval_end;
    uint rng_seed = params.rng_seed;

    float clamp_indirect = params.clamp_indirect;
    float bounce_offset = params.bounce_offset;
    bool ignore_light_occlusion = (bool)params.ignore_light_occlusion;
    bool include_background = (bool)params.include_background;
    float3 backdrop = params.backdrop;
    bool output_denoise_aux = (bool)params.output_denoise_aux;

    uint2 pixel = uint2(crop_start_x + thread_idx.x, crop_start_y + thread_idx.y);
    if (pixel.x >= crop_start_x + crop_width || pixel.y >= crop_start_y + crop_height) {
        return;
    }

    uint2 full_render_size = uint2(full_render_width, full_render_height);

    BoxPixelFilter pixel_filter;
    float2 pixel_center = (float2)(pixel) + float2(0.5, 0.5);

    float3 pixel_value = float3(0.0);
    float3 denoise_aux_albedo = float3(0.0);

    PTRenderSampler sampler = PTRenderSampler(full_render_size, pixel, spp, spp_interval_start, rng_seed);
    for (uint32_t s = spp_interval_start; s < spp_interval_end; ++s) {
        float2 pixel_sample_offset = spp <= 1 ? float2(0.0) : pixel_filter.sample(sampler.rng.next2d());
        float2 pixel_sample_pos = (pixel_center + pixel_sample_offset) / (float2)(full_render_size);
        RayDesc ray = params.camera.spawn_ray(pixel_sample_pos, 0.0, float.maxValue);

        // uint32_t hit_prim = scene.ray_intersect_opaque_closest(ray);
        // if (hit_prim != (uint32_t)(~0)) {
        //     pixel_value += scene->primitives[hit_prim].basecolor;
        // }

        float3 L = float3(0.0f);
        float3 beta = float3(1.0f);
        float pdf_wi_phase = 0.0f;
        uint32_t prev_prim_id = (uint32_t)(~0);
        for (int bounce = 0; bounce < bounces + 1; ++bounce) {
            // let hit = scene.sample_free_flight_exp_decomp(ray, prev_prim_id, sampler);
            let hit = scene.sample_free_flight_linear(ray, prev_prim_id, sampler);
            if (!hit.valid()) {
                // Unidirectional (bsdf/phase function sampling) strategy
                int num_skylights = (int)light_system.num_skylights();
                for (int light_index = 0; light_index < num_skylights; ++light_index) {
                    EqualAreaSkyLight skylight = light_system.get_skylight<GSRLightParser>(light_index);
                    float3 wi = normalize(ray.Direction);
                    float3 Le = skylight.eval(wi, light_system);
                    if (bounce == 0) {
                        if (include_background) {
                            L += beta * Le;
                        }
                    } else {
                        float pr_light = light_system.probability(light_index);
                        float pdf_wi_light = skylight.pdf(ray.Origin, wi, float.maxValue, light_system);
                        float mis_weight = power_heur<2>(pdf_wi_phase, pdf_wi_light * pr_light);
                        float3 beta_uni = Le * mis_weight;
                        if (bounce >= 2 && clamp_indirect > 0.0f) {
                            beta_uni = min(beta_uni, float3(clamp_indirect));
                        }
                        L += beta * beta_uni;
                    }
                }
                if (bounce == 0 && !include_background) {
                    L = backdrop;
                    // return {false, color3::Zero()};
                }
                break;
            }

            uint32_t prim_id = hit.prim_id;
            Gaussian p = scene->primitives[prim_id];
            GaussianMaterial mat = materials[prim_id];
            if (bounce == 0 && output_denoise_aux) {
                denoise_aux_albedo += saturate(mat.closure.basecolor);
            }
            // TODO: Gaussian lights / self emission
            if (mat.light_index >= 0) {
                // Assume only gaussian lights + sky lights.
                // const GaussianLight *light =
                // static_cast<const GaussianLight *>(in.light_sampler->get(material.light_index));
                GaussianLight light = (light_system.get_light<GSRLightParser>(mat.light_index) as GaussianLight).value;
                float3 wi = normalize(ray.Direction);
                float wi_dist;
                // already hit
                float3 Le = light.Le;
                if (bounce == 0) {
                    L += beta * Le;
                } else {
                    // thread_monitor_check(material.light_index >= 0);
                    float pr_light = light_system.probability(mat.light_index);
                    // A light can be too small or too un-important to cause this to underflow.
                    // In this case we treat it as a delta light and ignore the unidirectional strategy.
                    if (pr_light > 0.0f) {
                        float pdf_wi_light = light.pdf(ray.Origin, wi, hit.t0, light_system); // TODO: Also fix this?
                        float mis_weight = power_heur<2>(pdf_wi_phase, pdf_wi_light * pr_light);
                        float3 beta_uni = Le * mis_weight;
                        // thread_monitor_check(beta_uni.allFinite());
                        if (bounce >= 2 && clamp_indirect > 0.0f) {
                            beta_uni = min(beta_uni, float3(clamp_indirect));
                        }
                        L += beta * beta_uni;
                    }
                }
            }

            if (bounce == bounces) {
                break;
            }

            float3 wo = -ray.Direction;
            // TODO: Fix this!!!!
            // float3 hit_start_pos = dot((p.mu - ray.Origin), ray.Direction) * ray.Direction + ray.Origin;
            float3 hit_start_pos = fma(ray.Direction, hit.t0, ray.Origin);
            // NEE (light sampling) strategy
            // float3 beta_nee = next_event_estimate(in, sample, material, hit_start_pos, wo, pl, sampler);
            float3 beta_nee = next_event_estimate(hit, hit_start_pos, wo, p, mat, sampler, scene, light_system,
                                                  bounce_offset, ignore_light_occlusion);
            if (bounce >= 1 && clamp_indirect > 0.0f) {
                beta_nee = min(beta_nee, float3(clamp_indirect));
            }
            L += beta * beta_nee;

            float3 wi_next_bounce;
            float3 beta_phase =
                mat.sample(wo, wi_next_bounce, sampler.rng.next2d(), sampler.rng.next(), sampler.rng.next2d());
            if (is_zero(beta_phase)) {
                break;
            }
            pdf_wi_phase = mat.mis_pdf(wo, wi_next_bounce);

            beta *= beta_phase;
            // TODO
            // ray = RayEx(hit_start_pos, wi_next_bounce, bounce_offset, inf, prim_id, p, normal_filter_threshold);
            ray = RayDesc(hit_start_pos, bounce_offset, wi_next_bounce, float.maxValue);
            prev_prim_id = prim_id;

            // Russian roulette
            float max_beta = max3(beta.r, beta.g, beta.b);
            if (max_beta < 1.0f && bounce >= 1) {
                float q = max(0.0f, 1.0f - max_beta);
                if (sampler.rng.next() < q)
                    break;
                beta /= 1.0f - q;
                // thread_monitor_check(beta.allFinite());
            }
        }

        pixel_value += L;

        // let hit = scene.sample_free_flight_exp_decomp(ray, sampler);
        // if (hit.valid()) {
        //     pixel_value += scene->primitives[hit.prim_id].basecolor;
        // }
    }

    linear_accumulate_rt(render_target, pixel, pixel_value, spp_interval_start, spp_interval_end);
    // DEBUG
    // pixel_value = float3(pixel_center.x / full_render_size.x, pixel_center.y / full_render_size.y, 0.0);
    // DEBUG
    if (output_denoise_aux) {
        linear_accumulate_rt(denoise_aux_albedo_target, pixel, denoise_aux_albedo, spp_interval_start,
                             spp_interval_end);
    }
}

// https://github.com/KhronosGroup/ToneMapping/blob/main/PBR_Neutral/README.md
float3 tonemapper_khronos_pbr_neutral(float3 color)
{
    // The end of the brightness range where colors are mapped linearly
    const float start_compression = 0.8 - 0.04;
    // A parameter controling the strength of desaturation for oversaturated
    // colors
    const float desaturation = 0.15;
    // Non-linearly compress dark colors to compensate for the Fresnel term
    // in shading models
    float darkest = min(color.r, min(color.g, color.b));
    float offset = (darkest < 0.08) ? (darkest - 6.25 * darkest * darkest) : 0.04;
    color -= float3(offset);
    // If no channel has a value above start_compression, we only use this
    // linear offset
    float brightest = max(color.r, max(color.g, color.b));
    if (brightest < start_compression)
        return color;
    else {
        // Otherwise compress colors using a rational function
        float compressed = 1.0 - start_compression;
        float new_brightest = 1.0 - compressed * compressed / (brightest + compressed - start_compression);
        color *= new_brightest / brightest;
        // Desaturate bright colors a bit
        float weight = 1.0 - 1.0 / (desaturation * (brightest - new_brightest) + 1.0);
        return lerp(color, float3(new_brightest), weight);
    }
}

// https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl
float3 tonemapper_aces(float3 color)
{
    // sRGB => XYZ => D65_2_D60 => AP1 => RRT_SAT
    static const float3x3 aces_in = { { 0.59719, 0.35458, 0.04823 },
                                      { 0.07600, 0.90834, 0.01566 },
                                      { 0.02840, 0.13383, 0.83777 } };
    // ODT_SAT => XYZ => D60_2_D65 => sRGB
    static const float3x3 aces_out = { { 1.60475, -0.53108, -0.07367 },
                                       { -0.10208, 1.10813, -0.00605 },
                                       { -0.00327, -0.07276, 1.07602 } };
    float3 v = mul(aces_in, color);
    float3 w = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    return mul(aces_out, w);
}

enum TonemapMode
{
    Clamp,
    ACES,
    KhronosPbrNeutral,
}

struct PostKernelPushConstants
{
    TonemapMode tonemap_mode;
}

[shader("compute")]
[numthreads(32, 32, 1)]
void post_kernel(uint3 thread_idx: SV_DispatchThreadID, uniform PostKernelPushConstants c, RWTexture2D<float4> input,
                 RWTexture2D<float4> output)
{
    // hdr -> ldr
    // manual sRGB? (we cannot use sRGB format since we are not using the raster pipeline)
    uint32_t width, height;
    input.GetDimensions(width, height);
    // unused(num_levels);

    if (thread_idx.x >= width || thread_idx.y >= height) {
        return;
    }

    uint2 pixel = uint2(thread_idx.x, thread_idx.y);
    float3 in_value = input[pixel].rgb;

    float3 tonemapped_value;
    if (c.tonemap_mode == TonemapMode::Clamp) {
        tonemapped_value = saturate(in_value);
    } else if (c.tonemap_mode == TonemapMode::ACES) {
        tonemapped_value = tonemapper_aces(in_value);
    } else {
        tonemapped_value = tonemapper_khronos_pbr_neutral(in_value);
    }

    output[pixel] = float4(linear_to_srgb(tonemapped_value), 1.0f);
}

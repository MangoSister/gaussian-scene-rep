#pragma once
// -----------------------------------------------------------------------------
// Throwaway instrumentation for measuring .gsrc on-the-fly decode counts.
//
// Counts, per render frame, how many times a Gaussian is decoded at the kd-tree
// leaf sites, how many of those decodes are redundant (the same prim_id was
// already decoded earlier in the SAME traversal), and how many lead to a real
// in-range intersection. This splits the decode overhead into:
//   (B) redundant   = total - distinct   -> removable by a per-traversal memo
//   (A) miss-waste  = total - useful      -> needs a cheaper reject (e.g. AABB)
//
// Header-only and guarded by GSR_DECODE_STATS. To remove: set the macro to 0,
// or delete this file together with its decode_stats_* call sites.
// -----------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <vector>

// Set to 1 to re-enable the decode-count instrumentation (small per-decode cost).
#ifndef GSR_DECODE_STATS
#define GSR_DECODE_STATS 0
#endif

#if GSR_DECODE_STATS

struct DecodeStatsTLS
{
    uint64_t total = 0;        // every kd-tree leaf-site visit
    uint64_t distinct = 0;     // first visit of a prim_id within a traversal
    uint64_t useful = 0;       // decodes whose intersect_ellipsoid hit in range
    uint64_t traversals = 0;   // kd-tree leaf-loop traversals
    uint64_t cache_hits = 0;   // prim() calls served by the per-thread decode memo
    uint64_t cache_misses = 0; // prim() calls that ran a real decode_gaussian
    uint32_t epoch = 0;        // bumped per traversal; stamps distinct-ness
    std::vector<uint32_t> stamp;
};

inline std::mutex &decode_stats_mutex()
{
    static std::mutex m;
    return m;
}
inline std::vector<DecodeStatsTLS *> &decode_stats_registry()
{
    static std::vector<DecodeStatsTLS *> r;
    return r;
}

inline thread_local DecodeStatsTLS tls_decode_stats;
inline thread_local bool tls_decode_stats_registered = false;

// Returns this thread's stats block, registering it for aggregation on first use.
inline DecodeStatsTLS &decode_stats_tls()
{
    if (!tls_decode_stats_registered) {
        std::lock_guard<std::mutex> lk(decode_stats_mutex());
        decode_stats_registry().push_back(&tls_decode_stats);
        tls_decode_stats_registered = true;
    }
    return tls_decode_stats;
}

// Call once at the start of every kd-tree leaf-loop traversal.
inline void decode_stats_begin_traversal()
{
    DecodeStatsTLS &s = decode_stats_tls();
    ++s.traversals;
    ++s.epoch; // a fresh epoch => every prim_id decode is "distinct" again
}

// Call once for every Gaussian decode performed at a leaf site.
inline void decode_stats_count(uint32_t prim_id)
{
    DecodeStatsTLS &s = decode_stats_tls();
    ++s.total;
    if (prim_id >= s.stamp.size())
        s.stamp.resize((size_t)prim_id + 1, 0);
    if (s.stamp[prim_id] != s.epoch) {
        s.stamp[prim_id] = s.epoch;
        ++s.distinct;
    }
}

// Call when a decoded Gaussian yields an in-range ellipsoid intersection.
inline void decode_stats_hit() { ++decode_stats_tls().useful; }

// Call inside prim(): the per-thread memo served / missed this decode request.
inline void decode_stats_cache_hit() { ++decode_stats_tls().cache_hits; }
inline void decode_stats_cache_miss() { ++decode_stats_tls().cache_misses; }

// Zero the counters across all threads (epoch stays monotonic).
inline void decode_stats_reset()
{
    std::lock_guard<std::mutex> lk(decode_stats_mutex());
    for (DecodeStatsTLS *s : decode_stats_registry()) {
        s->total = s->distinct = s->useful = s->traversals = 0;
        s->cache_hits = s->cache_misses = 0;
    }
}

inline void decode_stats_report(const char *tag)
{
    std::lock_guard<std::mutex> lk(decode_stats_mutex());
    uint64_t total = 0, distinct = 0, useful = 0, traversals = 0, cache_hits = 0, cache_misses = 0;
    for (const DecodeStatsTLS *s : decode_stats_registry()) {
        total += s->total;
        distinct += s->distinct;
        useful += s->useful;
        traversals += s->traversals;
        cache_hits += s->cache_hits;
        cache_misses += s->cache_misses;
    }
    if (total == 0) {
        std::printf("[decode_stats] %s: no decodes recorded\n", tag);
        std::fflush(stdout);
        return;
    }
    std::printf("[decode_stats] %s\n", tag);
    std::printf("  leaf-site visits   : %llu\n", (unsigned long long)total);
    std::printf("  distinct/traversal : %llu  (%.1f%% of visits)\n", (unsigned long long)distinct,
                100.0 * (double)distinct / (double)total);
    std::printf("  redundant (B)      : %llu  (%.1f%% of visits)\n", (unsigned long long)(total - distinct),
                100.0 * (double)(total - distinct) / (double)total);
    std::printf("  useful hits (A)    : %llu  (%.1f%% of visits)  -> %.1f%% of visits are decode-then-miss\n",
                (unsigned long long)useful, 100.0 * (double)useful / (double)total,
                100.0 * (double)(total - useful) / (double)total);
    std::printf("  traversals         : %llu  (avg %.2f visits each)\n", (unsigned long long)traversals,
                (double)total / (double)std::max<uint64_t>(traversals, 1));
    if (cache_hits + cache_misses > 0) {
        uint64_t probes = cache_hits + cache_misses;
        std::printf("  memo cache hits    : %llu  (%.1f%% of probes served from cache)\n",
                    (unsigned long long)cache_hits, 100.0 * (double)cache_hits / (double)probes);
        std::printf("  actual decodes     : %llu  (cache misses; vs %llu distinct floor)\n",
                    (unsigned long long)cache_misses, (unsigned long long)distinct);
    }
    std::fflush(stdout);
}

#else // GSR_DECODE_STATS == 0 : no-op stubs

inline void decode_stats_begin_traversal() {}
inline void decode_stats_count(uint32_t) {}
inline void decode_stats_hit() {}
inline void decode_stats_cache_hit() {}
inline void decode_stats_cache_miss() {}
inline void decode_stats_reset() {}
inline void decode_stats_report(const char *) {}

#endif

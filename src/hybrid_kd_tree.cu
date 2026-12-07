#include "hybrid_kd_tree.h"
#include "ks/cuda/api_error.h"
#include "ks/cuda/basic.cuh"
#include "ks/cuda/vecmath.cuh"
#include "ks/parallel.h"

#include <numeric>

#include <cuda.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>

using namespace ksc;

namespace hykd
{

inline int log2_int(uint64_t v)
{
#if defined(_MSC_VER)
    unsigned long lz = 0;
#if defined(_WIN64)
    _BitScanReverse64(&lz, v);
#else
    if (_BitScanReverse(&lz, v >> 32))
        lz += 32;
    else
        _BitScanReverse(&lz, v & 0xffffffff);
#endif // _WIN64
    return lz;
#else
    return 63 - __builtin_clzll(v);
#endif
}

enum class EdgeType
{
    Start,
    End
};

struct BoundEdge
{
    BoundEdge() = default;

    CUDA_HOST_DEVICE BoundEdge(float t, int prim_num, bool starting) : t(t), prim_num(prim_num)
    {
        type = starting ? EdgeType::Start : EdgeType::End;
    }

    CUDA_HOST_DEVICE bool operator<(const BoundEdge &other) const
    {
        if (t < other.t) {
            return true;
        } else if (t == other.t) {
            return (int)type < (int)other.type;
        } else {
            return false;
        }
        // return cuda::std::tie(t, type) < cuda::std::tie(other.t, other.type);
    }

    float t;
    EdgeType type;
    int prim_num;
};

struct SubtreeWorkContext
{
    ks::BlockAllocator allocator;

    std::vector<int> primitive_indices;

    struct
    {
        std::array<std::vector<BoundEdge>, 3> host;
        std::array<thrust::device_vector<BoundEdge>, 3> device;
    } edges;

    std::vector<int> prim_nums;
    std::vector<int> prims0;
    std::vector<int> prims1;

    cudaStream_t stream = (cudaStream_t)(0);

    ~SubtreeWorkContext()
    {
        if (stream) {
            cuda_check(cudaStreamDestroy(stream));
        }
    }

    SubtreeWorkContext() = default;

    SubtreeWorkContext(uint32_t n_prims, int max_depth) //
        : allocator(sizeof(KdTreeBuildNode) * 256, 1024 * 1024 * 4)
    {
        // Allocate working memory for kd-tree construction
        for (int i = 0; i < 3; ++i) {
            edges.host[i].resize(2 * n_prims);
            edges.device[i].resize(2 * n_prims);
        }

        // Initialize _primNums_ for kd-tree construction
        prim_nums.resize(n_prims);
        std::iota(prim_nums.begin(), prim_nums.end(), 0);

        prims0.resize(n_prims);
        prims1.resize((max_depth + 1) * n_prims);

        cuda_check(cudaStreamCreate(&stream));
    }

    SubtreeWorkContext(HybridKdTreeBuilder::ParallelBuildSubtreeTask &subtree)
        : allocator(sizeof(KdTreeBuildNode) * 256, 1024 * 1024 * 4)
    {
        uint32_t n_prims = subtree.prim_nums.size();

        // Allocate working memory for kd-tree construction
        for (int i = 0; i < 3; ++i) {
            edges.host[i].resize(2 * n_prims);
            edges.device[i].resize(2 * n_prims);
        }

        // Initialize _primNums_ for kd-tree construction
        prim_nums = std::move(subtree.prim_nums);

        prims0.resize(n_prims);
        prims1.resize((subtree.depth + 1) * n_prims);

        cuda_check(cudaStreamCreate(&stream));
    }

    SubtreeWorkContext(const SubtreeWorkContext &other) = delete;

    SubtreeWorkContext &operator=(const SubtreeWorkContext &other) = delete;

    SubtreeWorkContext(SubtreeWorkContext &&other) noexcept : SubtreeWorkContext() { swap(*this, other); }

    SubtreeWorkContext &operator=(SubtreeWorkContext &&other) noexcept
    {
        if (this != &other) {
            swap(*this, other);
        }
        return *this;
    }

    friend void swap(SubtreeWorkContext &x, SubtreeWorkContext &y) noexcept
    {
        using std::swap;

        swap(x.allocator, y.allocator);
        swap(x.primitive_indices, y.primitive_indices);
        swap(x.edges, y.edges);
        swap(x.prim_nums, y.prim_nums);
        swap(x.prims0, y.prims0);
        swap(x.prims1, y.prims1);
        swap(x.stream, y.stream);
    }
};

HybridKdTreeBuilder::HybridKdTreeBuilder(std::span<const AABB3> prim_bounds, const AABB3 &total_bound, int isect_cost,
                                         int traversal_cost, float empty_bonus, int max_prims, int max_depth)
    : total_bound(total_bound), isect_cost(isect_cost), traversal_cost(traversal_cost), max_prims(max_prims),
      empty_bonus(empty_bonus), all_prim_bounds(prim_bounds)
{
    // Build kd-tree aggregate
    if (max_depth <= 0)
        max_depth = std::round(8 + 1.3f * log2_int(prim_bounds.size()));

    // parallel_build_depth_threshold = 0;
    parallel_build_depth_threshold = std::max(0, max_depth - 10); // 2^10 = 1024 subtrees
    int upper_max_depth = max_depth - parallel_build_depth_threshold;

    parallel_build_size_threshold = 256;

    // Serial build top levels
    SubtreeWorkContext upper_ctx((uint32_t)prim_bounds.size(), upper_max_depth);
    KdTreeBuildNode *root = upper_ctx.allocator.allocate_typed<KdTreeBuildNode>();
    build_recursive(root, total_bound, max_depth, 0, upper_ctx.prim_nums, upper_ctx.prims0, upper_ctx.prims1,
                    upper_ctx);
    // Parallel build bottom subtrees
    uint32_t n_subtrees = (uint32_t)pending_subtrees.size();
    std::vector<SubtreeWorkContext> subtree_ctx(n_subtrees);

    // Set this to -1 to disable further queueing
    parallel_build_depth_threshold = -1;

    ks::parallel_for(n_subtrees, [&](uint32_t index) {
        auto &subtree = pending_subtrees[index];
        auto &sub_ctx = subtree_ctx[index];
        sub_ctx = SubtreeWorkContext(subtree);
        KdTreeBuildNode *subtree_root = sub_ctx.allocator.allocate_typed<KdTreeBuildNode>();
        if (subtree.child_idx == 0) {
            subtree.parent->i.left = subtree_root;
        } else {
            subtree.parent->i.right = subtree_root;
        }
        build_recursive(subtree_root, subtree.bound, subtree.depth, subtree.bad_refines, sub_ctx.prim_nums,
                        sub_ctx.prims0, sub_ctx.prims1, sub_ctx);
    });

    // Grafting and compacting
    compact_storage.clear();
    n_nodes = 0;
    n_prim_refs = 0;
    graft_and_compact_recursive(root, -1, upper_ctx, subtree_ctx);
}

void HybridKdTreeBuilder::build_recursive(KdTreeBuildNode *node, const AABB3 &node_bound, int depth, int bad_refines,
                                          std::span<const int> prim_nums, std::span<int> prims0, std::span<int> prims1,
                                          SubtreeWorkContext &ctx)
{
    ++n_nodes;
    // Initialize leaf node if termination criteria met
    if (prim_nums.size() <= max_prims || depth == 0) {
        node->init_leaf(prim_nums, &ctx.primitive_indices);
        return;
    }

    // Initialize interior node and continue recursion
    // Choose split axis position for interior node
    int best_axis = -1, best_offset = -1;
    float best_cost = inf, leaf_cost = isect_cost * prim_nums.size();
    float inv_total_sa = 1 / node_bound.surface_area();
    // Choose which axis to split along
    int axis = node_bound.largest_axis();

    // Choose split along axis and attempt to partition primitives
    int retries = 0;
    size_t n_primitives = prim_nums.size();
retrySplit:
    // Initialize edges for _axis_
    if (parallel_build_depth_threshold == -1) {
        ks::parallel_for(
            n_primitives,
            [&](size_t i) {
                int pn = prim_nums[i];
                const AABB3 &b = all_prim_bounds[pn];
                ctx.edges.host[axis][2 * i] = BoundEdge(b.min[axis], pn, true);
                ctx.edges.host[axis][2 * i + 1] = BoundEdge(b.max[axis], pn, false);
            },
            (size_t)256);
    } else {
        for (size_t i = 0; i < n_primitives; ++i) {
            int pn = prim_nums[i];
            const AABB3 &b = all_prim_bounds[pn];
            ctx.edges.host[axis][2 * i] = BoundEdge(b.min[axis], pn, true);
            ctx.edges.host[axis][2 * i + 1] = BoundEdge(b.max[axis], pn, false);
        }
    }

    // Sort _edges_ for _axis_
    // std::sort(ctx.edges[axis].begin(), ctx.edges[axis].begin() + 2 * n_primitives,
    //          [](const BoundEdge &e0, const BoundEdge &e1) -> bool {
    //              return std::tie(e0.t, e0.type) < std::tie(e1.t, e1.type);
    //          });

    uint32_t n_sort_size = 2 * n_primitives;
    if (n_sort_size >= 1024) {
        thrust::copy(ctx.edges.host[axis].begin(), ctx.edges.host[axis].begin() + n_sort_size,
                     ctx.edges.device[axis].begin());
        thrust::sort(thrust::cuda::par.on(ctx.stream), ctx.edges.device[axis].begin(),
                     ctx.edges.device[axis].begin() + n_sort_size);
        thrust::copy(ctx.edges.device[axis].begin(), ctx.edges.device[axis].begin() + n_sort_size,
                     ctx.edges.host[axis].begin());
        // cuda_check(cudaStreamSynchronize(ctx.stream));
    } else {
        std::sort(ctx.edges.host[axis].begin(), ctx.edges.host[axis].begin() + n_sort_size,
                  [](const BoundEdge &e0, const BoundEdge &e1) -> bool {
                      return std::tie(e0.t, e0.type) < std::tie(e1.t, e1.type);
                  });
    }

    // Compute cost of all splits for _axis_ to find best
    int n_below = 0, n_above = prim_nums.size();
    for (size_t i = 0; i < 2 * prim_nums.size(); ++i) {
        if (ctx.edges.host[axis][i].type == EdgeType::End)
            --n_above;
        float edge_t = ctx.edges.host[axis][i].t;
        if (edge_t > node_bound.min[axis] && edge_t < node_bound.max[axis]) {
            // Compute child surface areas for split at _edgeT_
            vec3 d = node_bound.max - node_bound.min;
            int other_axis_0 = (axis + 1) % 3, otherAxis1 = (axis + 2) % 3;
            float below_sa = 2 * (d[other_axis_0] * d[otherAxis1] +
                                  (edge_t - node_bound.min[axis]) * (d[other_axis_0] + d[otherAxis1]));
            float above_sa = 2 * (d[other_axis_0] * d[otherAxis1] +
                                  (node_bound.max[axis] - edge_t) * (d[other_axis_0] + d[otherAxis1]));

            // Compute cost for split at _i_th edge
            float p_below = below_sa * inv_total_sa, pAbove = above_sa * inv_total_sa;
            float eb = (n_above == 0 || n_below == 0) ? empty_bonus : 0;
            float cost = traversal_cost + isect_cost * (1 - eb) * (p_below * n_below + pAbove * n_above);
            // Update best split if this is lowest cost so far
            if (cost < best_cost) {
                best_cost = cost;
                best_axis = axis;
                best_offset = i;
            }
        }
        if (ctx.edges.host[axis][i].type == EdgeType::Start)
            ++n_below;
    }
    ASSERT(n_below == n_primitives && n_above == 0);

    // Try to split along another axis if no good splits were found
    if (best_axis == -1 && retries < 2) {
        ++retries;
        axis = (axis + 1) % 3;
        goto retrySplit;
    }

    // Create leaf if no good splits were found
    if (best_cost > leaf_cost)
        ++bad_refines;
    if ((best_cost > 4 * leaf_cost && n_primitives < 16) || best_axis == -1 || bad_refines == 3) {
        node->init_leaf(prim_nums, &ctx.primitive_indices);
        return;
    }

    // Classify primitives with respect to split
    int n0 = 0, n1 = 0;
    for (int i = 0; i < best_offset; ++i)
        if (ctx.edges.host[best_axis][i].type == EdgeType::Start)
            prims0[n0++] = ctx.edges.host[best_axis][i].prim_num;
    for (int i = best_offset + 1; i < 2 * n_primitives; ++i)
        if (ctx.edges.host[best_axis][i].type == EdgeType::End)
            prims1[n1++] = ctx.edges.host[best_axis][i].prim_num;

    float t_split = ctx.edges.host[best_axis][best_offset].t;
    AABB3 bounds0 = node_bound;
    bounds0.max[best_axis] = t_split;
    AABB3 bounds1 = node_bound;
    bounds1.min[best_axis] = t_split;

    node->init_interior(best_axis, t_split, ctx.allocator);
    if (depth <= parallel_build_depth_threshold && n0 > parallel_build_size_threshold) {
        // queue for parallel build
        ParallelBuildSubtreeTask subtree;
        subtree.parent = node;
        subtree.child_idx = 0;
        subtree.depth = depth - 1;
        subtree.bad_refines = bad_refines;
        subtree.bound = bounds0;
        subtree.prim_nums.resize(n0);
        std::copy_n(prims0.begin(), n0, subtree.prim_nums.begin());
        pending_subtrees.emplace_back(std::move(subtree));
    } else {
        // direct recursion
        build_recursive(node->i.left, bounds0, depth - 1, bad_refines, prims0.subspan(0, n0), prims0,
                        prims1.subspan(n1), ctx);
    }
    if (depth <= parallel_build_depth_threshold && n1 > parallel_build_size_threshold) {
        // queue for parallel build
        ParallelBuildSubtreeTask subtree;
        subtree.parent = node;
        subtree.child_idx = 1;
        subtree.depth = depth - 1;
        subtree.bad_refines = bad_refines;
        subtree.bound = bounds1;
        subtree.prim_nums.resize(n1);
        std::copy_n(prims1.begin(), n1, subtree.prim_nums.begin());
        pending_subtrees.emplace_back(std::move(subtree));
    } else {
        // direct recursion
        build_recursive(node->i.right, bounds1, depth - 1, bad_refines, prims1.subspan(0, n1), prims0,
                        prims1.subspan(n1), ctx);
    }
}

void HybridKdTreeBuilder::graft_and_compact_recursive(const KdTreeBuildNode *old_node, int branch,
                                                      const SubtreeWorkContext &upper_ctx,
                                                      std::span<const SubtreeWorkContext> subtree_ctx)
{
    constexpr size_t node_size_u32 = sizeof(CompactKdTreeNode) / sizeof(uint32_t);

    ++n_nodes;

    size_t old_n = compact_storage.size();
    if (old_node->is_leaf()) { // leaf
        int n_prims = old_node->n_primitives();
        compact_storage.resize(old_n + node_size_u32 + std::max(n_prims - 1, 0));
        CompactKdTreeNode &node = reinterpret_cast<CompactKdTreeNode &>(compact_storage[old_n]);
        node.init_leaf(n_prims);
        uint32_t *p = node.primitives();
        for (uint32_t i = 0; i < n_prims; i++) {
            if (branch == -1) {
                p[i] = upper_ctx.primitive_indices[old_node->primitive_indices_offset + i];
            } else {
                p[i] = subtree_ctx[branch].primitive_indices[old_node->primitive_indices_offset + i];
            }
        }
        n_prim_refs += n_prims;
    } else {
        int left_branch = branch;
        int right_branch = branch;
        if (branch == -1) {
            for (int b = 0; b < (int)pending_subtrees.size(); ++b) {
                if (pending_subtrees[b].parent == old_node && pending_subtrees[b].child_idx == 0) {
                    left_branch = b;
                    break;
                }
            }
            for (int b = 0; b < (int)pending_subtrees.size(); ++b) {
                if (pending_subtrees[b].parent == old_node && pending_subtrees[b].child_idx == 1) {
                    right_branch = b;
                    break;
                }
            }
        }
        compact_storage.resize(old_n + node_size_u32);
        graft_and_compact_recursive(old_node->i.left, left_branch, upper_ctx, subtree_ctx);
        CompactKdTreeNode &node = reinterpret_cast<CompactKdTreeNode &>(compact_storage[old_n]);
        ASSERT(compact_storage.size() < 0xFFFFFFFFllu); // TODO: will this overflow?
        node.init_interior(old_node->split_axis(), (uint32_t)compact_storage.size(), old_node->split_pos());
        graft_and_compact_recursive(old_node->i.right, right_branch, upper_ctx, subtree_ctx);
    }
}

} // namespace hykd
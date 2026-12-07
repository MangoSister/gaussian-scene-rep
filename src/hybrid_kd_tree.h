#pragma once

#include "ks/cuda/aabb.cuh"
#include "ks/memory_util.h"

#include <array>
#include <numeric>
#include <span>

namespace hykd
{

struct KdTreeBuildNode
{
    void init_leaf(std::span<const int> prim_nums, std::vector<int> *primitive_indices)
    {
        flags = 3;
        n_prims = prim_nums.size();
        primitive_indices_offset = primitive_indices->size();
        for (int pn : prim_nums)
            primitive_indices->push_back(pn);
    }

    void init_interior(int axis, float s, ks::BlockAllocator &node_allocator)
    {
        flags = axis;
        i.split = s;
        i.left = node_allocator.allocate_typed<KdTreeBuildNode>();
        i.right = node_allocator.allocate_typed<KdTreeBuildNode>();
    }

    float split_pos() const { return i.split; }
    int n_primitives() const { return n_prims; }
    int split_axis() const { return flags & 3; }
    bool is_leaf() const { return (flags & 3) == 3; }

    // Interior: 0, 1, 2
    // Leaf: 3
    uint32_t flags : 2;
    uint32_t n_prims : 30;

    union {
        int primitive_indices_offset; // leaf
        struct
        {
            // Interior
            float split;
            KdTreeBuildNode *left;
            KdTreeBuildNode *right;
        } i;
    };
};

struct CompactKdTreeNode
{
    void init_leaf(uint32_t n_prims)
    {
        //
        flags = (n_prims << 2) | 3;
    }

    void init_interior(uint32_t axis, uint32_t above_child, float s)
    {
        flags = (above_child << 2) | axis;
        split = s;
    }

    bool is_leaf() const { return (flags & 3) == 3; }
    // Interior:
    uint32_t split_axis() const { return flags & 3; }
    float split_pos() const { return split; }
    uint32_t above_child() const { return flags >> 2; }
    // Leaf:
    uint32_t n_primitives() const { return flags >> 2; }
    uint32_t *primitives() { return &first_prim; }
    const uint32_t *primitives() const { return &first_prim; }

    std::array<uint32_t, 2> cast_to_u32() const { return {flags, first_prim}; }

    uint32_t flags;
    union {
        float split;         // Interior
        uint32_t first_prim; // Leaf
    };
};

struct SubtreeWorkContext;

struct HybridKdTreeBuilder
{
    HybridKdTreeBuilder(std::span<const ksc::AABB3> bounds, const ksc::AABB3 &total_bound, int isect_cost = 5,
                        int traversal_cost = 1, float empty_bonus = 0.5, int maxPrims = 1, int max_depth = -1);

    void build_recursive(KdTreeBuildNode *node, const ksc::AABB3 &node_bound, int depth, int bad_refines,
                         std::span<const int> prim_nums, std::span<int> prims0, std::span<int> prims1,
                         SubtreeWorkContext &ctx);

    void graft_and_compact_recursive(const KdTreeBuildNode *old_node, int branch, const SubtreeWorkContext &upper_ctx,
                                     std::span<const SubtreeWorkContext> subtree_ctx);

    static constexpr int max_to_visit = 64;

    int isect_cost;
    int traversal_cost;
    int max_prims;
    float empty_bonus;
    ////
    // std::vector<int> primitive_indices;
    // std::unique_ptr<KdTreeNode[]> nodes;
    // int n_alloced_nodes;
    // int next_free_node;

    std::span<const ksc::AABB3> all_prim_bounds;
    ksc::AABB3 total_bound;

    int parallel_build_depth_threshold;
    int parallel_build_size_threshold;
    struct ParallelBuildSubtreeTask
    {
        KdTreeBuildNode *parent;
        int child_idx;
        int depth;
        int bad_refines;
        ksc::AABB3 bound;
        std::vector<int> prim_nums;
    };
    std::vector<ParallelBuildSubtreeTask> pending_subtrees;
    std::vector<uint32_t> compact_storage;
    uint32_t n_nodes;
    uint32_t n_prim_refs;
};
} // namespace hykd

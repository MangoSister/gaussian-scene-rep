implementing gsr;

import "../ks/gpu/shaders/ks";

struct CompactKdTreeNode
{
    bool is_leaf() { return (flags & 3) == 3; }

    uint32_t split_axis() { return uint32_t(flags & 3); }
    float split_pos() { return bit_cast<float>(data); }
    uint32_t above_child() { return flags >> 2; }

    uint32_t n_primitives() { return uint32_t(flags >> 2); }
    uint32_t first_prim() { return data; }
    // uint32_t *primitives() { return &data; }

    uint32_t flags;

    uint32_t data;
    // union {
    //     float split;    // Interior
    //     int first_prim; // Leaf
    // };
}

struct KdNodeToVisit
{
    uint32_t node_offset; // u32
    float tmin, tmax;
}

// TODO: // multi-level interface inheritance does not seem to work?
/*
int n_primitives = node.n_primitives();
for (int i = 0; i < n_primitives; ++i) {
    uint32_t prim_id = node_storage[node_offset + (i + 1)];
    Gaussian p = primitives[prim_id];
    // TODO
    // if (!is_self_occluded(ray, node->one_primitive_index, p)) {
    // Check one primitive inside leaf node
    if (let thit = p.intersect_ellipsoid(ray)) {
        if (!fn.prim_callback(GaussianSceneHit(thit[0], thit[1], prim_id), p)) {
            return;
        }
    }
}

if (!fn.node_callback()) {
    return;
}
*/

// interface GaussianSceneTraverseCallback
// {
//     [mutating]
//     bool prim_callback(GaussianSceneHit hit, Gaussian p);
//     [mutating]
//     bool node_callback();
// }

interface KdTreeTraverseCallback2
{
    [mutating]
    bool node_callback(uint32_t *node_storage, int node_offset, int node_n_prims, RayDesc ray_node);
}

struct KdTreeAccel
{
    AABB<3> total_bound;
    uint32_t *node_storage;

    static const int kd_tree_node_size_u32 = sizeof(CompactKdTreeNode) / sizeof(uint);

    void intersect_all<T>(RayDesc ray, inout T fn)
        where T : KdTreeTraverseCallback2
    {
        // Compute initial parametric range of ray inside kd-tree extent
        float tbound[2];
        if (!isect_ray_aabb(total_bound, ray.Origin, ray.Direction, ray.TMin, ray.TMax, tbound[0], tbound[1])) {
            return;
        }
        ray.TMin = tbound[0];
        ray.TMax = tbound[1];

        // Prepare to traverse kd-tree for ray
        float3 inv_dir = 1.0 / ray.Direction;

        static const int max_to_visit = 64;
        KdNodeToVisit to_visit[max_to_visit];
        int to_visit_index = 0;

        uint32_t node_offset = 0;
        while (true) { // TODO: double check while condition...
            // CompactKdTreeNode node = kd_tree_storage.LoadByteOffset<CompactKdTreeNode>(node_offset * sizeof(uint));
            CompactKdTreeNode *node = reinterpret<CompactKdTreeNode *>(&node_storage[node_offset]);
            // ++nodes_visited;
            if (!node.is_leaf()) {
                // Visit kd-tree interior node
                // Compute parametric distance along ray to split plane
                int axis = node.split_axis();
                // Get node child pointers for ray
                int first_child, second_child;
                bool below_first = (ray.Direction[axis] >= 0.0f);
                if (below_first) {
                    first_child = node_offset + kd_tree_node_size_u32;
                    second_child = node.above_child();
                } else {
                    first_child = node.above_child();
                    second_child = node_offset + kd_tree_node_size_u32;
                }
                float t_split = (node.split_pos() - ray.Origin[axis]) * inv_dir[axis];
                if (isnan(t_split) || ray.TMax <= t_split) {
                    node_offset = first_child;
                } else if (ray.TMin >= t_split) {
                    node_offset = second_child;
                } else {
                    // Enqueue _secondChild_ in todo list
                    to_visit[to_visit_index].node_offset = node_offset;
                    to_visit[to_visit_index].tmin = t_split;
                    to_visit[to_visit_index].tmax = ray.TMax;
                    ++to_visit_index;

                    node_offset = first_child;
                    ray.TMax = t_split;
                }

            } else {
                // Check for intersections inside leaf node
                int n_primitives = node.n_primitives();
                if (!fn.node_callback(node_storage, node_offset, n_primitives, ray)) {
                    return;
                }

                // Grab next node to visit from todo list
                if (to_visit_index == 0) {
                    break;
                } else {
                    to_visit_index = to_visit_index - 1;
                    node_offset = to_visit[to_visit_index].node_offset;
                    ray.TMin = to_visit[to_visit_index].tmin;
                    ray.TMax = to_visit[to_visit_index].tmax;
                }
            }
        }

        return;
    }

    void intersect_all_reverse<T>(RayDesc ray, inout T fn)
        where T : KdTreeTraverseCallback2
    {
        // Compute initial parametric range of ray inside kd-tree extent
        float tbound[2];
        if (!isect_ray_aabb(total_bound, ray.Origin, ray.Direction, ray.TMin, ray.TMax, tbound[0], tbound[1])) {
            return;
        }
        ray.TMin = tbound[0];
        ray.TMax = tbound[1];

        // Prepare to traverse kd-tree for ray
        float3 inv_dir = 1.0 / ray.Direction;

        static const int max_to_visit = 64;
        KdNodeToVisit to_visit[max_to_visit];
        int to_visit_index = 0;

        uint32_t node_offset = 0;
        while (true) { // TODO: double check while condition...
            // CompactKdTreeNode node = kd_tree_storage.LoadByteOffset<CompactKdTreeNode>(node_offset * sizeof(uint));
            CompactKdTreeNode *node = reinterpret<CompactKdTreeNode *>(&node_storage[node_offset]);
            // ++nodes_visited;
            if (!node.is_leaf()) {
                // Visit kd-tree interior node
                // Compute parametric distance along ray to split plane
                int axis = node.split_axis();
                // Get node child pointers for ray
                int first_child, second_child;
                bool below_first = (ray.Direction[axis] >= 0.0f);
                if (below_first) {
                    first_child = node_offset + kd_tree_node_size_u32;
                    second_child = node.above_child();
                } else {
                    first_child = node.above_child();
                    second_child = node_offset + kd_tree_node_size_u32;
                }
                float t_split = (node.split_pos() - ray.Origin[axis]) * inv_dir[axis];
                if (isnan(t_split) || ray.TMax <= t_split) {
                    node_offset = first_child;
                } else if (ray.TMin >= t_split) {
                    node_offset = second_child;
                } else {
                    // Enqueue _secondChild_ in todo list
                    to_visit[to_visit_index].node_offset = node_offset;
                    to_visit[to_visit_index].tmin = ray.TMin;
                    to_visit[to_visit_index].tmax = t_split;
                    ++to_visit_index;

                    node_offset = second_child;
                    ray.TMin = t_split;
                }

            } else {
                // Check for intersections inside leaf node
                int n_primitives = node.n_primitives();
                if (!fn.node_callback(node_storage, node_offset, n_primitives, ray)) {
                    return;
                }

                // Grab next node to visit from todo list
                if (to_visit_index == 0) {
                    break;
                } else {
                    to_visit_index = to_visit_index - 1;
                    node_offset = to_visit[to_visit_index].node_offset;
                    ray.TMin = to_visit[to_visit_index].tmin;
                    ray.TMax = to_visit[to_visit_index].tmax;
                }
            }
        }

        return;
    }
}

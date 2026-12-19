#pragma once

// A triangle tree in one float table: preorder nodes (bounds, escape offset, triangle count) with up to
// 4 triangles (9 coordinates + an id) in each leaf. The GPU walks it without a stack (Distance node,
// render-time Clip Geo).

#include <bv/shader_ops.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <vector>

namespace bvtree
{
using bv::kDistanceBounds;
using bv::kDistanceTriangle;

struct DistanceTriangle
{
    std::array<std::array<float, 3>, 3> points;
    uint32_t object;
};

// Build a preorder tree with an escape offset per node. A shader can prune it without a traversal stack.
inline void packDistanceTree(std::vector<DistanceTriangle>::iterator first, std::vector<DistanceTriangle>::iterator last,
                      std::vector<float>& table, size_t base)
{
    const size_t node = table.size();
    table.resize(node + kDistanceBounds);
    std::copy(first->points[0].begin(), first->points[0].end(), table.begin() + node);
    std::copy(first->points[0].begin(), first->points[0].end(), table.begin() + node + 3);
    for (auto tri = first; tri != last; ++tri)
        for (const auto& point : tri->points)
            for (int axis = 0; axis < 3; ++axis)
            {
                table[node + axis] = std::min(table[node + axis], point[axis]);
                table[node + 3 + axis] = std::max(table[node + 3 + axis], point[axis]);
            }
    const auto count = last - first;
    if (count <= 4)
    {
        table[node + 7] = float(count);
        for (auto tri = first; tri != last; ++tri)
        {
            for (const auto& point : tri->points)
                table.insert(table.end(), point.begin(), point.end());
            table.push_back(std::bit_cast<float>(tri->object));
        }
    }
    else
    {
        int axis = 0;
        for (int a = 1; a < 3; ++a)
            if (table[node + 3 + a] - table[node + a] > table[node + 3 + axis] - table[node + axis])
                axis = a;
        const auto middle = first + count / 2;
        std::nth_element(first, middle, last, [axis](const DistanceTriangle& a, const DistanceTriangle& b) {
            auto center = [axis](const DistanceTriangle& t) {
                return t.points[0][axis] + t.points[1][axis] + t.points[2][axis];
            };
            return center(a) < center(b);
        });
        packDistanceTree(first, middle, table, base);
        packDistanceTree(middle, last, table, base);
    }
    table[node + 6] = std::bit_cast<float>(uint32_t(table.size() - base));
}


} // namespace bvtree

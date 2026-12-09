// Automated tests of the fur generator (core/src/fur.cpp) against the Shared Groom Map Spec v2.
// No GPU needed. Run: C:\build\BrianVision\RelWithDebInfo\fur_tests.exe  (exit code 0 = all passed)

#include "bv/fur.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace bv;

// Defined by bv_third_party. Its stb headers are private to bv_core.
extern "C" int stbi_write_png(const char* filename, int w, int h, int comp, const void* data, std::ptrdiff_t stride);

namespace
{

int g_failed = 0, g_passed = 0;

void check(bool ok, const std::string& what, double got = NAN, double want = NAN)
{
    if (ok)
        ++g_passed;
    else
        ++g_failed;
    if (std::isnan(got))
        std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    else
        std::printf("%s  %s (got %.5g, want %.5g)\n", ok ? "ok  " : "FAIL", what.c_str(), got, want);
}
bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

Vec3 sub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double len(Vec3 a) { return std::sqrt(double(a.x) * a.x + double(a.y) * a.y + double(a.z) * a.z); }
double dotv(Vec3 a, Vec3 b) { return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z; }
Vec3 pt(const CurveSet& c, size_t i) { return {c.points[i][0], c.points[i][1], c.points[i][2]}; }
size_t strandEnd(const CurveSet& c, size_t s) { return s + 1 < c.strandStarts.size() ? c.strandStarts[s + 1] : c.points.size(); }

// A flat square of size x size cm in the XZ plane (normal +Y), n x n quads. UV u along +X, v along +Z
// (or, rotated, u along +Z and v along -X).
Mesh plane(float size = 10.0f, int n = 20, bool rotatedUv = false)
{
    Mesh m;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i)
        {
            const float u = float(i) / n, v = float(j) / n;
            m.positions.push_back({(u - 0.5f) * size, 0.0f, (v - 0.5f) * size});
            m.normals.push_back({0, 1, 0});
            m.uvs.push_back(rotatedUv ? Vec2{v, 1.0f - u} : Vec2{u, v});
        }
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
        {
            const uint32_t a = uint32_t(j * (n + 1) + i), b = a + 1, c = a + uint32_t(n + 1), d = c + 1;
            // Wound so the face normal is +Y (counter-clockwise seen from above).
            m.indices.insert(m.indices.end(), {a, c, b, b, c, d});
        }
    return m;
}

// A constant map (1 x 1 texels).
FurImage constant(float r, float g, float b, float a)
{
    FurImage img;
    img.width = img.height = 1;
    img.rgba = {r, g, b, a};
    return img;
}

FurParams plain()
{
    FurParams p;
    p.density = 20.0f;
    p.length = 2.0f;
    p.lengthVariance = 0.0f;
    p.segments = 8;
    p.maxLean = 90.0f;
    p.memoryBudgetMb = 0.0f; // no budget
    return p;
}

// Average unit direction of (tip - root) projected on the plane, and the mean lean of the first segment.
struct Shape
{
    Vec3 dir{0, 0, 0};
    double leanDeg = 0;
    double meanLength = 0;
    size_t hairs = 0;
};
Shape measure(const CurveSet& c, Vec3 normal = {0, 1, 0})
{
    Shape s;
    double sx = 0, sy = 0, sz = 0;
    for (size_t h = 0; h < c.strandStarts.size(); ++h)
    {
        const size_t a = c.strandStarts[h], b = strandEnd(c, h);
        if (b < a + 2)
            continue;
        const Vec3 first = sub(pt(c, a + 1), pt(c, a));
        const double up = dotv(first, normal) / len(first);
        s.leanDeg += std::acos(std::max(-1.0, std::min(1.0, up))) * 180.0 / 3.14159265358979;
        Vec3 d = sub(pt(c, b - 1), pt(c, a));
        const double dn = dotv(d, normal);
        d = {float(d.x - normal.x * dn), float(d.y - normal.y * dn), float(d.z - normal.z * dn)};
        const double l = len(d);
        if (l > 1e-9)
            sx += d.x / l, sy += d.y / l, sz += d.z / l;
        double arc = 0;
        for (size_t k = a + 1; k < b; ++k)
            arc += len(sub(pt(c, k), pt(c, k - 1)));
        s.meanLength += arc;
        ++s.hairs;
    }
    if (s.hairs)
    {
        s.leanDeg /= double(s.hairs);
        s.meanLength /= double(s.hairs);
        const double l = std::sqrt(sx * sx + sy * sy + sz * sz);
        if (l > 0)
            s.dir = {float(sx / l), float(sy / l), float(sz / l)};
    }
    return s;
}

CurveSet grow(const Mesh& m, const FurParams& p, const FurMaps& maps, FurStats* stats = nullptr, const Mesh* rest = nullptr,
              const Mesh* end = nullptr)
{
    CurveSet c;
    FurStats s = generateFur(m, p, maps, c, rest, end);
    if (stats)
        *stats = s;
    return c;
}

void testUdim()
{
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path folder = fs::temp_directory_path() / ("bv_fur_udim_" + std::to_string(stamp));
    std::error_code ec;
    if (!fs::create_directory(folder, ec))
    {
        check(false, "UDIM PNG fixtures");
        return;
    }
    auto path = [&](const char* name) { return (folder / name).string(); };
    const unsigned char alongU[] = {255, 128, 255, 255};
    const unsigned char alongV[] = {128, 255, 127, 127, 128, 255, 127, 127};
    const char* files[] = {"groom.1001.png", "groom.1002.png", "groom.1011.png", "sparse.1001.png", "sparse.1011.png"};
    const bool written = stbi_write_png(path(files[0]).c_str(), 1, 1, 4, alongU, 4) &&
                         stbi_write_png(path(files[1]).c_str(), 2, 1, 4, alongV, 8) &&
                         stbi_write_png(path(files[2]).c_str(), 2, 1, 4, alongV, 8) &&
                         stbi_write_png(path(files[3]).c_str(), 2, 1, 4, alongV, 8);
    std::ofstream(path(files[4])) << "corrupt tile";
    check(written, "UDIM PNG fixtures");

    FurMaps maps;
    FurMapPaths paths;
    std::vector<std::string> warnings;
    paths.groom = path("groom.<UDIM>.png");
    loadFurMaps(paths, maps, warnings);
    check(warnings.empty() && maps.groom.tiles.size() == 3, "UDIM discovers mixed-size tiles");

    Mesh wide = plane();
    for (Vec2& uv : wide.uvs)
        uv.x *= 2.0f;
    const FurParams p = plain();
    const CurveSet c = grow(wide, p, maps);
    size_t counts[2]{};
    bool lengths = true, directions = true;
    for (size_t h = 0; h < c.strandStarts.size(); ++h)
    {
        const Vec3 root = pt(c, c.strandStarts[h]);
        const int side = root.x < 0.0f ? 0 : 1;
        ++counts[side];
        const Vec3 delta = sub(pt(c, strandEnd(c, h) - 1), root);
        lengths &= near(len(delta), side == 0 ? p.length : p.length * 127.0 / 255.0, 1e-3);
        directions &= (side == 0 ? delta.x : delta.z) > 0.999 * len(delta);
    }
    check(near(double(counts[0]), 1000, 30) && near(double(counts[1]), 1000 * 127.0 / 255.0, 15),
          "UDIM density follows tiles 1001 and 1002");
    check(lengths && counts[0] && counts[1], "UDIM length follows tiles 1001 and 1002");
    check(directions && counts[0] && counts[1], "UDIM direction follows tile U and V");

    Mesh upper = plane();
    for (Vec2& uv : upper.uvs)
        uv.y += 1.0f;
    const Shape row = measure(grow(upper, p, maps));
    check(near(double(row.hairs), 2000 * 127.0 / 255.0, 30) && near(row.meanLength, p.length * 127.0 / 255.0, 1e-3),
          "UDIM second row uses tile 1011");

    Mesh seam = plane(10.0f, 2);
    for (Vec2& uv : seam.uvs)
        uv.x *= 2.0f;
    // These roots share a UV at u = 1, with triangles on opposite sides of the border.
    const std::vector<FurRoot> edgeRoots{{0, 0, 1}, {2, 0, 0}};
    CurveSet edge;
    FurStats edgeStats;
    growFur(seam, seam, edgeRoots, p, maps, edge, edgeStats);
    check(edge.strandStarts.size() == 2 &&
              near(len(sub(pt(edge, strandEnd(edge, 0) - 1), pt(edge, edge.strandStarts[0]))), p.length, 1e-3) &&
              near(len(sub(pt(edge, strandEnd(edge, 1) - 1), pt(edge, edge.strandStarts[1]))), p.length * 127.0 / 255.0, 1e-3),
          "UDIM border samples the tile on each triangle's side");

    paths.groom = path("sparse.<udim>.png");
    loadFurMaps(paths, maps, warnings);
    check(warnings.size() == 1 && warnings.back().find(files[4]) != std::string::npos, "UDIM warns about unreadable tiles");
    const CurveSet sparse = grow(wide, p, maps);
    const CurveSet absent = grow(wide, p, {});
    auto rightHalf = [](const CurveSet& curves) {
        std::vector<Vec3> points;
        for (size_t h = 0; h < curves.strandStarts.size(); ++h)
            if (pt(curves, curves.strandStarts[h]).x >= 0.0f)
                for (size_t i = curves.strandStarts[h]; i < strandEnd(curves, h); ++i)
                    points.push_back(pt(curves, i));
        return points;
    };
    const auto missing = rightHalf(sparse), defaults = rightHalf(absent);
    check(!defaults.empty() && missing.size() == defaults.size() &&
              std::equal(missing.begin(), missing.end(), defaults.begin(), [](Vec3 a, Vec3 b) { return len(sub(a, b)) == 0; }),
          "UDIM missing tile uses absent groom defaults");

    paths.groom = path("absent.<UDIM>.png");
    warnings.clear();
    loadFurMaps(paths, maps, warnings);
    check(warnings.size() == 1 && !maps.groom.valid(), "UDIM warns when no filenames match");

    paths.groom = path(files[0]);
    warnings.clear();
    loadFurMaps(paths, maps, warnings);
    float rgba[4]{};
    maps.groom.sample(1.75f, 0.5f, rgba);
    check(warnings.empty() && maps.groom.valid() && maps.groom.tiles.empty() && rgba[0] == 1 && rgba[3] == 1,
          "Untiled PNG path still loads and clamps");

    for (const char* file : files)
        fs::remove(folder / file, ec);
    fs::remove(folder, ec);
}

} // namespace

int main()
{
    const Mesh flat = plane();
    const double area = 100.0; // cm^2

    std::printf("-- Groom R/G: direction --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        maps.style = constant(0.5f, 1, 1, 1); // flatness 0.5 -> 45 degrees
        struct Case
        {
            float r, g;
            Vec3 want;
            const char* name;
        } cases[] = {{1.0f, 0.5f, {1, 0, 0}, "R > 0.5 -> right (+U = +X)"},
                     {0.0f, 0.5f, {-1, 0, 0}, "R < 0.5 -> left (-U = -X)"},
                     {0.5f, 1.0f, {0, 0, 1}, "G > 0.5 -> up (+V = +Z)"},
                     {0.5f, 0.0f, {0, 0, -1}, "G < 0.5 -> down (-V = -Z)"}};
        for (const Case& k : cases)
        {
            maps.groom = constant(k.r, k.g, 1, 1);
            const Shape s = measure(grow(flat, p, maps));
            check(dotv(s.dir, k.want) > 0.999, k.name, dotv(s.dir, k.want), 1.0);
        }
        // Rotated UVs: U now runs along +Z, so "right" follows it (the MikkTSpace frame, not the world).
        maps.groom = constant(1.0f, 0.5f, 1, 1);
        const Shape s = measure(grow(plane(10.0f, 20, true), p, maps));
        check(dotv(s.dir, {0, 0, 1}) > 0.999, "rotated UVs: R > 0.5 follows +U (+Z)", dotv(s.dir, {0, 0, 1}), 1.0);
    }

    std::printf("-- diagonal comb leans as much as a straight comb --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        maps.style = constant(0.5f, 1, 1, 1);
        maps.groom = constant(1.0f, 0.5f, 1, 1);
        const Shape straight = measure(grow(flat, p, maps));
        maps.groom = constant(1.0f, 1.0f, 1, 1);
        const Shape diagonal = measure(grow(flat, p, maps));
        check(near(straight.leanDeg, 45.0, 0.01), "straight comb at flatness 0.5: 45 degrees", straight.leanDeg, 45.0);
        check(near(diagonal.leanDeg, straight.leanDeg, 0.01), "diagonal comb leans the same", diagonal.leanDeg, straight.leanDeg);
        const Vec3 want{float(1 / std::sqrt(2.0)), 0, float(1 / std::sqrt(2.0))};
        check(dotv(diagonal.dir, want) > 0.999, "diagonal comb points along +U+V", dotv(diagonal.dir, want), 1.0);
        // Magnitude only says which way: a weak push (0.6) leans exactly as far as a full one (1.0).
        maps.groom = constant(0.6f, 0.5f, 1, 1);
        const Shape weak = measure(grow(flat, p, maps));
        check(near(weak.leanDeg, straight.leanDeg, 0.01), "weak direction (R 0.6) leans as much as R 1.0", weak.leanDeg, straight.leanDeg);
        // Below 0.02 there is no direction: the Default Direction (90 = +V) is used.
        maps.groom = constant(0.505f, 0.5f, 1, 1);
        const Shape none = measure(grow(flat, p, maps));
        check(dotv(none.dir, {0, 0, 1}) > 0.999, "magnitude < 0.02 -> Default Direction (+V)", dotv(none.dir, {0, 0, 1}), 1.0);
        p.defaultDirection = 0.0f;
        const Shape none0 = measure(grow(flat, p, maps));
        check(dotv(none0.dir, {1, 0, 0}) > 0.999, "Default Direction 0 -> +U", dotv(none0.dir, {1, 0, 0}), 1.0);
        // Opposite directions averaged by filtering still give a full-strength direction after normalizing:
        // a 2-texel map (right, slightly-less-right) sampled between them.
        FurImage two;
        two.width = 2, two.height = 1;
        two.rgba = {1.0f, 0.5f, 1, 1, 0.55f, 0.5f, 1, 1};
        maps.groom = two;
        const Shape between = measure(grow(flat, p, maps));
        check(near(between.leanDeg, 45.0, 0.01), "filtered direction normalized after filtering", between.leanDeg, 45.0);
    }

    std::printf("-- Groom B: length, Groom A: density --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        maps.style = constant(0.0f, 1, 1, 1); // straight up
        maps.groom = constant(0.5f, 0.5f, 1.0f, 1.0f);
        const Shape full = measure(grow(flat, p, maps));
        check(near(full.meanLength, 2.0, 1e-3), "B = 1 -> full Length", full.meanLength, 2.0);
        maps.groom = constant(0.5f, 0.5f, 0.5f, 1.0f);
        const Shape half = measure(grow(flat, p, maps));
        check(near(half.meanLength, 1.0, 1e-3), "B = 0.5 -> half Length", half.meanLength, 1.0);
        maps.groom = constant(0.5f, 0.5f, 0.0f, 1.0f);
        check(grow(flat, p, maps).strandStarts.empty(), "B = 0 -> no hair");

        maps.groom = constant(0.5f, 0.5f, 1.0f, 0.0f);
        check(grow(flat, p, maps).strandStarts.empty(), "A = 0 -> bald");
        maps.groom = constant(0.5f, 0.5f, 1.0f, 1.0f);
        const size_t all = grow(flat, p, maps).strandStarts.size();
        check(near(double(all), p.density * area, p.density * area * 0.03), "A = 1 -> Density x area hairs", double(all),
              p.density * area);
        maps.groom = constant(0.5f, 0.5f, 1.0f, 0.5f);
        const size_t halfCount = grow(flat, p, maps).strandStarts.size();
        check(near(double(halfCount), 0.5 * double(all), 0.05 * double(all)), "A = 0.5 -> half the hairs", double(halfCount),
              0.5 * double(all));
        // Striped density: hairs only where A = 1 (left half of the map).
        FurImage stripes;
        stripes.width = 2, stripes.height = 1;
        stripes.rgba = {0.5f, 0.5f, 1, 1, 0.5f, 0.5f, 1, 0};
        maps.groom = stripes;
        const CurveSet c = grow(flat, p, maps);
        size_t left = 0;
        for (size_t h = 0; h < c.strandStarts.size(); ++h)
            left += pt(c, c.strandStarts[h]).x < 0.0f ? 1 : 0;
        // Bilinear, clamped: A is 1 up to u=0.25, falls to 0 at u=0.75: about 7/8 of the hairs on the left.
        check(c.strandStarts.size() > 0 && near(double(left) / double(c.strandStarts.size()), 0.875, 0.02), "striped density: hair where A is high",
              double(left) / double(c.strandStarts.size()), 0.875);
        // Length variance: lengths within [L (1 - v), L].
        p.lengthVariance = 0.5f;
        maps.groom = constant(0.5f, 0.5f, 1.0f, 1.0f);
        const CurveSet v = grow(flat, p, maps);
        double mn = 1e9, mx = 0;
        for (size_t h = 0; h < v.strandStarts.size(); ++h)
        {
            double arc = 0;
            for (size_t k = v.strandStarts[h] + 1; k < strandEnd(v, h); ++k)
                arc += len(sub(pt(v, k), pt(v, k - 1)));
            mn = std::min(mn, arc), mx = std::max(mx, arc);
        }
        check(mn >= 1.0 - 1e-3 && mx <= 2.0 + 1e-3 && mx - mn > 0.9, "Length Variance 0.5: lengths in [1, 2] cm", mn, 1.0);
    }

    std::printf("-- Style R: flatness, Max Lean --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        maps.groom = constant(1.0f, 0.5f, 1, 1);
        maps.style = constant(0.0f, 1, 1, 1);
        check(near(measure(grow(flat, p, maps)).leanDeg, 0.0, 0.01), "flatness 0 -> along the normal", measure(grow(flat, p, maps)).leanDeg, 0.0);
        maps.style = constant(1.0f, 1, 1, 1);
        check(near(measure(grow(flat, p, maps)).leanDeg, 90.0, 0.01), "flatness 1 -> flat", measure(grow(flat, p, maps)).leanDeg, 90.0);
        p.maxLean = 60.0f;
        check(near(measure(grow(flat, p, maps)).leanDeg, 60.0, 0.01), "flatness 1, Max Lean 60 -> 60 degrees",
              measure(grow(flat, p, maps)).leanDeg, 60.0);
        maps.style = constant(0.5f, 1, 1, 1);
        check(near(measure(grow(flat, p, maps)).leanDeg, 30.0, 0.01), "flatness 0.5, Max Lean 60 -> 30 degrees",
              measure(grow(flat, p, maps)).leanDeg, 30.0);
        // No Style map = flatness 1 (every channel 1.0): the hair lies at Max Lean.
        maps.style = FurImage();
        check(near(measure(grow(flat, p, maps)).leanDeg, 60.0, 0.01), "no Style map -> flatness 1", measure(grow(flat, p, maps)).leanDeg, 60.0);
    }

    std::printf("-- Style G / B / A: curl, clump, frizz scale --\n");
    {
        FurParams p = plain();
        p.curlRadius = 0.2f;
        p.curlFrequency = 2.0f;
        p.curlRandomness = 0.0f;
        p.segments = 64;
        FurMaps maps;
        maps.groom = constant(0.5f, 0.5f, 1, 1);
        // Curl: hair straight up; distance of points from the root's vertical line (past the ramp) = radius x G.
        auto curlRadius = [&](float g) {
            maps.style = constant(0.0f, g, 1, 1);
            const CurveSet c = grow(flat, p, maps);
            double sum = 0;
            size_t n = 0;
            for (size_t h = 0; h < c.strandStarts.size(); ++h)
            {
                const size_t a = c.strandStarts[h], b = strandEnd(c, h);
                const Vec3 root = pt(c, a);
                for (size_t k = a; k < b; ++k)
                    if (double(k - a) / double(b - a - 1) > 0.15)
                    {
                        const Vec3 d = sub(pt(c, k), root);
                        sum += std::sqrt(double(d.x) * d.x + double(d.z) * d.z), ++n;
                    }
            }
            return n ? sum / double(n) : 0.0;
        };
        const double r1 = curlRadius(1.0f), rh = curlRadius(0.5f), r0 = curlRadius(0.0f);
        check(near(r1, 0.2, 0.004), "curl G = 1 -> radius 0.2", r1, 0.2);
        check(near(rh, 0.1, 0.002), "curl G = 0.5 -> radius 0.1", rh, 0.1);
        check(near(r0, 0.0, 1e-6), "curl G = 0 -> straight", r0, 0.0);
        p.curlRadius = 0.0f;

        // Clump: shape 0 pulls every point by amount x B; a tip's distance to its guide's tip shrinks by (1 - amount B).
        p.clumpCount = 30;
        p.clumpAmount = 0.8f;
        p.clumpShape = 0.0f;
        p.lengthVariance = 0.0f;
        maps.groom = constant(1.0f, 0.5f, 1, 1);
        auto tipToGuide = [&](float b) {
            maps.style = constant(0.5f, 1, b, 1);
            const CurveSet c = grow(flat, p, maps);
            CurveSet guides;
            growFurGuides(flat, p, maps, guides);
            double sum = 0;
            for (size_t h = 0; h < c.strandStarts.size(); ++h)
            {
                // Nearest guide root (brute force), then the guide's tip.
                const Vec3 root = pt(c, c.strandStarts[h]);
                size_t best = 0;
                double bd = 1e30;
                for (size_t g = 0; g < guides.strandStarts.size(); ++g)
                {
                    const double d = len(sub(pt(guides, guides.strandStarts[g]), {root.x, 0.0f, root.z}));
                    if (d < bd)
                        bd = d, best = g;
                }
                const Vec3 gt = pt(guides, strandEnd(guides, best) - 1);
                sum += len(sub(pt(c, strandEnd(c, h) - 1), gt));
            }
            return sum / double(c.strandStarts.size());
        };
        p.clumpAmount = 0.0f;
        const double off = tipToGuide(1.0f);
        p.clumpAmount = 0.8f;
        const double on = tipToGuide(1.0f), onHalf = tipToGuide(0.5f);
        check(near(on / off, 1.0 - 0.8, 0.03), "clump B = 1, amount 0.8 -> tips 0.2 x as far from the clump centre", on / off, 0.2);
        check(near(onHalf / off, 1.0 - 0.4, 0.03), "clump B = 0.5 -> 0.6 x as far", onHalf / off, 0.6);
        p.clumpCount = 0;

        // Frizz: displacement from the unfrizzed hair is proportional to Style A.
        p.frizzRoot = 0.05f;
        p.frizzTip = 0.2f;
        maps.style = constant(0.5f, 1, 1, 1);
        p.frizzRoot = p.frizzTip = 0.0f;
        const CurveSet base = grow(flat, p, maps);
        p.frizzRoot = 0.05f;
        p.frizzTip = 0.2f;
        auto frizz = [&](float a) {
            maps.style = constant(0.5f, 1, 1, a);
            const CurveSet c = grow(flat, p, maps);
            double sum = 0;
            for (size_t i = 0; i < c.points.size(); ++i)
                sum += len(sub(pt(c, i), pt(base, i)));
            return sum / double(c.points.size());
        };
        const double f1 = frizz(1.0f), fh = frizz(0.5f), f0 = frizz(0.0f);
        check(f1 > 0.01 && near(fh / f1, 0.5, 1e-3), "frizz A = 0.5 -> half the displacement of A = 1", fh / f1, 0.5);
        check(near(f0, 0.0, 1e-7), "frizz A = 0 -> none", f0, 0.0);
        // Roots stay on the surface whatever curl / frizz do.
        maps.style = constant(0.5f, 1, 1, 1);
        p.curlRadius = 0.3f;
        const CurveSet c = grow(flat, p, maps);
        double worst = 0;
        for (uint32_t s : c.strandStarts)
            worst = std::max(worst, std::fabs(double(c.points[s][1]) - double(c.points[s][3])));
        check(worst < 1e-5, "roots sit on the surface (centre one radius above)", worst, 0.0);
    }

    std::printf("-- stability, cap, motion, thickness --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        maps.groom = constant(1.0f, 0.5f, 1, 1);
        const CurveSet a = grow(flat, p, maps), b = grow(flat, p, maps);
        check(a.points.size() == b.points.size() && std::equal(a.points.begin(), a.points.end(), b.points.begin()),
              "same seed -> identical fur");
        p.seed = 2;
        const CurveSet c = grow(flat, p, maps);
        check(c.points.size() != a.points.size() || !std::equal(a.points.begin(), a.points.end(), c.points.begin()),
              "another seed -> different fur");
        p.seed = 1;
        // Deformed mesh (stretched to 3x along X), roots from the rest mesh: same hairs, same order.
        Mesh stretched = flat;
        for (Vec3& v : stretched.positions)
            v.x *= 3.0f;
        const CurveSet d = grow(stretched, p, maps, nullptr, &flat);
        bool follow = d.strandStarts.size() == a.strandStarts.size();
        for (size_t h = 0; follow && h < a.strandStarts.size(); ++h)
        {
            const Vec3 ra = pt(a, a.strandStarts[h]), rd = pt(d, d.strandStarts[h]);
            follow = near(rd.x, ra.x * 3.0, 1e-4) && near(rd.z, ra.z, 1e-4);
        }
        check(follow, "deforming mesh with a rest pose: same hairs, roots follow the surface");
        // Safety cap: 500 hairs; thinned hairs are thicker (coverage kept).
        p.maxHairs = 500;
        FurStats st;
        const CurveSet capped = grow(flat, p, maps, &st);
        check(near(double(capped.strandStarts.size()), 500.0, 60.0), "Max Hair Count 500", double(capped.strandStarts.size()), 500.0);
        check(near(capped.points[0][3] / a.points[0][3], 1.0 / std::sqrt(st.thinning), 1e-3), "thinned hairs thickened by 1/sqrt(kept)",
              capped.points[0][3] / a.points[0][3], 1.0 / std::sqrt(st.thinning));
        // Thinned subset is the same hairs every time (a subset of the full fur's roots).
        p.maxHairs = 2000000;
        // Thickness root -> tip.
        const size_t e = strandEnd(a, 0) - 1;
        check(near(a.points[a.strandStarts[0]][3], 0.5 * p.thicknessRoot, 1e-7) && near(a.points[e][3], 0.5 * p.thicknessTip, 1e-7),
              "radius = thickness / 2 at root and tip");
        // Motion: the mesh at shutter close moved 1 cm along X -> every point moves 1 cm, points half way.
        Mesh moved = flat;
        for (Vec3& v : moved.positions)
            v.x += 1.0f;
        const CurveSet m = grow(flat, p, maps, nullptr, nullptr, &moved);
        bool motionOk = m.motion.size() == m.points.size();
        for (size_t i = 0; motionOk && i < m.motion.size(); ++i)
            motionOk = near(m.motion[i].x, 1.0, 1e-4) && near(m.motion[i].y, 0.0, 1e-4) && near(m.points[i][0], a.points[i][0] + 0.5, 1e-4);
        check(motionOk, "motion keys: points move with the surface (half way + motion)");
        // Auto LOD: a camera far away gives fewer segments, never more than Segments.
        p.autoLod = true;
        p.lodCamera = {0, 0, 1000.0f};
        p.lodPixelAngle = 0.0005f;
        const CurveSet far = grow(flat, p, maps);
        const size_t farPts = far.points.size() / far.strandStarts.size();
        check(farPts >= 3 && farPts < size_t(p.segments) + 1, "auto LOD: fewer segments far away", double(farPts - 1), 2.0);
        p.autoLod = false;
        // Viewport keep fraction: about that share, a subset of the full fur.
        p.keepFraction = 0.1f;
        const CurveSet tenth = grow(flat, p, maps);
        check(near(double(tenth.strandStarts.size()), 0.1 * a.strandStarts.size(), 0.03 * a.strandStarts.size()), "display 10%",
              double(tenth.strandStarts.size()), 0.1 * a.strandStarts.size());
    }

    std::printf("-- gravity --\n");
    {
        // A wall (normal +X), hair straight out; gravity 1 bends the tip 45 degrees down.
        Mesh wall = plane();
        for (Vec3& v : wall.positions)
            v = {0.0f, v.z, -v.x};
        for (Vec3& n : wall.normals)
            n = {1, 0, 0};
        FurParams p = plain();
        p.gravity = 1.0f;
        p.segments = 32;
        FurMaps maps;
        maps.style = constant(0.0f, 1, 1, 1);
        const CurveSet c = grow(wall, p, maps);
        const size_t a = c.strandStarts[0], b = strandEnd(c, 0);
        const Vec3 last = sub(pt(c, b - 1), pt(c, b - 2));
        const double angle = std::atan2(-double(last.y), double(last.x)) * 180.0 / 3.14159265358979;
        // The last segment's middle is at t = 1 - 1/64: direction (1, -t) -> atan(t).
        const double want = std::atan(1.0 - 1.0 / 64.0) * 180.0 / 3.14159265358979;
        check(near(angle, want, 0.2), "gravity 1: tip ~45 degrees down", angle, want);
        check(near(len(sub(pt(c, a + 1), pt(c, a))) * 32.0, 2.0, 1e-3), "gravity keeps the length");
    }

    std::printf("-- colour --\n");
    {
        FurParams p = plain();
        FurMaps maps;
        p.defaultColor = {0.5f, 0.25f, 0.1f};
        p.tipTint = {2.0f, 2.0f, 2.0f};
        CurveSet c = grow(flat, p, maps);
        const auto& root = c.attributes[0].values[0];
        const auto& tip = c.attributes[1].values[0];
        check(c.attributes[0].name == "furRootColor" && near(root[0], 0.5, 1e-6) && near(tip[0], 1.0, 1e-6),
              "root = Default Color, tip = root x Tip Tint");
        maps.color = constant(0.1f, 0.2f, 0.3f, 1);
        c = grow(flat, p, maps);
        check(near(c.attributes[0].values[5][2], 0.3, 1e-6), "Color Map gives the root colour");
        p.valueVariation = 0.5f;
        c = grow(flat, p, maps);
        double mn = 1e9, mx = 0;
        for (const auto& v : c.attributes[0].values)
            mn = std::min(mn, double(v[2])), mx = std::max(mx, double(v[2]));
        check(mn >= 0.15 - 1e-4 && mx <= 0.45 + 1e-4 && mx - mn > 0.25, "value variation 0.5: brightness x 0.5..1.5", mn, 0.15);
        std::vector<ShaderNode> nodes;
        const Material m = furMaterial(p, nodes);
        check(m.hair && m.hairAlbedoMix == 1.0f && m.baseColorTexture.node >= 0 && nodes.size() == 6, "colour-mode material: graph root -> tip");
        p.colorMode = 1;
        nodes.clear();
        const Material mel = furMaterial(p, nodes);
        check(mel.hair && mel.hairAlbedoMix == 0.0f && nodes.empty() && near(mel.metalness, p.melanin, 1e-6), "melanin-mode material");
    }

    std::printf("-- .fur.json --\n");
    {
        const std::string path = "fur_test_preset.fur.json";
        {
            std::ofstream f(path);
            f << R"({"groomSpec": 2, "name": "test",
  "maps": {"groom": "maps/test_groom.png", "style": "C:/abs/style.exr", "uvSet": "map1"},
  "params": {"density": 250, "length": 1.5, "maxLean": 70, "curlRadius": 0.1, "clumpCount": 400,
             "defaultColor": [0.1, 0.2, 0.3], "colorMode": "melanin", "autoLod": true, "seed": 7}})";
        }
        FurParams p;
        FurMapPaths m;
        std::string err;
        const bool ok = loadFurPreset(path, p, m, err);
        check(ok && p.density == 250.0f && p.length == 1.5f && p.maxLean == 70.0f && p.curlRadius == 0.1f && p.clumpCount == 400 &&
                  p.defaultColor.z == 0.3f && p.colorMode == 1 && p.autoLod && p.seed == 7,
              "preset parameters read" + (err.empty() ? std::string() : ": " + err));
        check(m.groom == "maps/test_groom.png" && m.style == "C:/abs/style.exr", "map paths: relative to the preset, absolute kept");
        {
            std::ofstream f(path);
            f << R"({"density": 3})";
        }
        check(!loadFurPreset(path, p, m, err), "a file without \"groomSpec\": 2 is refused");
        std::remove(path.c_str());
    }

    std::printf("-- UDIM tiles --\n");
    testUdim();
    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed ? 1 : 0;
}

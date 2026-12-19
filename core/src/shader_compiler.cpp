#include "shader_compiler.h"

#include <algorithm>

namespace bv
{

void ShaderCompiler::warn(const std::string& w)
{
    if (std::find(warnings_.begin(), warnings_.end(), w) == warnings_.end())
        warnings_.push_back(w);
}

int ShaderCompiler::addValue(const Value& v)
{
    values_.push_back(v);
    return int(values_.size() - 1);
}

int ShaderCompiler::visit(int index, int context, int depth)
{
    if (index < 0 || index >= int(nodes_.size()))
    {
        failed_ = true;
        return -1;
    }
    const ShaderNode& n = nodes_[index];
    if (depth > 64)
    {
        warn("Shader node '" + n.name + "' is part of a loop (or a chain over 64 nodes deep); it's ignored.");
        failed_ = true;
        return -1;
    }
    const auto key = std::make_pair(index, context);
    if (const auto it = memo_.find(key); it != memo_.end())
        return it->second;

    Value v = {};
    v.op.op = n.op;
    v.context = context;
    for (uint32_t k = 0; k < kNodeFloats; ++k)
        v.op.f[k] = n.f[k];
    for (uint32_t k = 0; k < kNodeInts; ++k)
        v.op.i[k] = n.i[k];
    for (uint32_t j = 0; j < kNodeInputs; ++j)
    {
        const NodeInput& in = n.in[j];
        v.op.c[j] = make_float4(in.value[0], in.value[1], in.value[2], in.value[3]);
        v.op.comp[j] = uint8_t(std::min<uint32_t>(in.component, 4));
        v.inputs[j] = -1;
        if (in.node < 0)
            continue;
        int childContext = context;
        if ((n.op == OpTriPlanar && j < 3) || (n.op == OpMatCap && j == 0) || (n.op == OpUvProjection && j == 0))
        {
            // Tri-planar: the image for each axis is read with that axis's projected coordinates;
            // matcap: with coordinates from the surface direction; UV Projection: with its projection's.
            contexts_.push_back({n.op == OpMatCap ? 4 : n.op == OpUvProjection ? 5 : int(j) + 1, &n});
            childContext = int(contexts_.size());
        }
        v.inputs[j] = visit(in.node, childContext, depth + 1);
        if (failed_)
            return -1;
    }

    // Tables (ramps, curves) go into the shared table once per node; offsets become absolute.
    auto tableBase = [&]() {
        const auto it = tableBase_.find(index);
        if (it != tableBase_.end())
            return it->second;
        const int base = int(out_.table.size());
        out_.table.insert(out_.table.end(), n.table.begin(), n.table.end());
        tableBase_[index] = base;
        return base;
    };
    switch (n.op)
    {
    case OpFile:
    case OpCameraMap:
    {
        const GpuTexRef r = textures_.reference(n.file, isColor_, folder_);
        v.op.i[0] = r.texture;
        break;
    }
    case OpRamp:
        v.op.i[2] += tableBase();
        break;
    case OpRemapValue:
    {
        const int base = tableBase();
        v.op.i[0] += base;
        v.op.i[2] += base;
        break;
    }
    case OpDistance:
        v.op.i[0] += tableBase();
        break;
    case OpTriPlanar:
        // A placement matrix (12 floats): i3 = its table offset + 1 (0: none), for the axis weights.
        v.op.i[3] = n.table.size() >= 12 ? tableBase() + 1 : 0;
        break;
    case OpRemapColor:
        v.op.i[1] += tableBase();
        break;
    case OpAttribute:
    case OpParticleInfo:
    {
        int slot = -1;
        if (!n.attribute.empty())
        {
            const auto it = std::find(out_.attributes.begin(), out_.attributes.end(), n.attribute);
            if (it != out_.attributes.end())
                slot = int(it - out_.attributes.begin());
            else if (out_.attributes.size() < kMaxAttributes)
            {
                out_.attributes.push_back(n.attribute);
                slot = int(out_.attributes.size() - 1);
            }
            else
                warn("More than " + std::to_string(kMaxAttributes) + " different attribute names are read by shader nodes; '" +
                     n.attribute + "' (" + n.name + ") is ignored.");
        }
        v.op.i[0] = slot;
        break;
    }
    default:
        break;
    }
    const int id = addValue(v);
    memo_[key] = id;
    return id;
}

void ShaderCompiler::compile(const TextureRef& ref, bool isColor, GpuTexRef& gpu)
{
    gpu.program = -1;
    gpu.programLength = 0;
    if (ref.node < 0)
        return;
    isColor_ = isColor;
    failed_ = false;
    values_.clear();
    memo_.clear();
    contexts_.clear();

    int root = visit(ref.node, 0, 0);
    if (failed_ || root < 0)
        return;
    if (ref.component > 0)
    {
        // Pick one channel of the result (e.g. a node's alpha into a roughness input).
        Value v = {};
        v.op.op = OpMath;
        v.op.i[0] = MathAdd;
        v.context = 0;
        for (uint32_t j = 0; j < kNodeInputs; ++j)
        {
            v.inputs[j] = -1;
            v.op.c[j] = make_float4(0, 0, 0, 0);
        }
        v.inputs[0] = root;
        v.op.comp[0] = uint8_t(std::min<uint32_t>(ref.component, 4));
        root = addValue(v);
    }

    // Lay the values out in order (children always come before the values reading them), with
    // OpSetUv steps where the texture-coordinate context changes, and give each value a register,
    // reusing registers once nothing later reads them.
    std::vector<int> uses(values_.size(), 0);
    for (const Value& v : values_)
        for (int in : v.inputs)
            if (in >= 0)
                ++uses[in];
    std::vector<int> reg(values_.size(), -1);
    std::vector<int> freeRegs;
    for (int r = int(kShaderRegisters) - 1; r >= 0; --r)
        freeRegs.push_back(r);

    std::vector<GpuShaderOp> program;
    int context = 0;
    for (size_t k = 0; k < values_.size(); ++k)
    {
        const Value& v = values_[k];
        if (freeRegs.empty())
        {
            failed_ = true;
            break;
        }
        if (v.context != context)
        {
            GpuShaderOp set = {};
            set.op = OpSetUv;
            set.out = uint8_t(freeRegs.back()); // writes nothing anyone reads
            for (uint32_t j = 0; j < kNodeInputs; ++j)
                set.in[j] = 0xff;
            if (v.context > 0)
            {
                const UvContext& c = contexts_[v.context - 1];
                set.i[0] = c.axis;
                set.i[1] = c.node->i[1];
                if ((c.axis == 5 || (c.axis >= 1 && c.axis <= 3)) && c.node->table.size() >= 12)
                {
                    // Placement matrix: i3 = table offset + 1 (the projection's own scale / offset / rotation unused).
                    set.i[3] = int(out_.table.size()) + 1;
                    out_.table.insert(out_.table.end(), c.node->table.begin(), c.node->table.begin() + 12);
                }
                if (c.axis == 5)
                {
                    // UV Projection: all its settings; the projection kind in i2.
                    set.i[2] = c.node->i[0];
                    for (uint32_t q = 0; q < kNodeFloats; ++q)
                        set.f[q] = c.node->f[q];
                }
                else
                    for (int q = 0; q < 9; ++q)
                        set.f[q] = c.node->f[2 + q];
            }
            program.push_back(set);
            context = v.context;
        }
        GpuShaderOp op = v.op;
        for (uint32_t j = 0; j < kNodeInputs; ++j)
            op.in[j] = v.inputs[j] >= 0 ? uint8_t(reg[v.inputs[j]]) : uint8_t(0xff);
        for (uint32_t j = 0; j < kNodeInputs; ++j)
            if (v.inputs[j] >= 0 && --uses[v.inputs[j]] == 0)
                freeRegs.push_back(reg[v.inputs[j]]);
        if (freeRegs.empty())
        {
            failed_ = true;
            break;
        }
        reg[k] = freeRegs.back();
        freeRegs.pop_back();
        op.out = uint8_t(reg[k]);
        program.push_back(op);
    }
    if (failed_)
    {
        warn("A shader-node graph needs more than " + std::to_string(kShaderRegisters) +
             " values at once; that material input is left unconnected.");
        return;
    }
    gpu.program = int32_t(out_.ops.size());
    gpu.programLength = uint32_t(program.size());
    out_.ops.insert(out_.ops.end(), program.begin(), program.end());
    if (ref.component > 0)
        gpu.channel = TexR; // already the chosen channel, spread to all four
}

} // namespace bv

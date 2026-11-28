#pragma once

// Turns the shader nodes feeding a material input into a list of GPU ops (internal to the core).
// See bv/shader_ops.h for the ops and device/shader_graph.h for how the GPU runs them.

#include "bv/scene.h"
#include "launch_params.h"
#include "textures.h"

#include <map>
#include <string>
#include <vector>

namespace bv
{

struct CompiledShaders
{
    std::vector<GpuShaderOp> ops;
    std::vector<float> table;            // ramp keys and curves of all programs
    std::vector<std::string> attributes; // attribute slot -> name (vertex colour set / user data)
};

class ShaderCompiler
{
public:
    ShaderCompiler(const std::vector<ShaderNode>& nodes, TextureManager& textures, const std::string& folder,
                   CompiledShaders& out, std::vector<std::string>& warnings)
        : nodes_(nodes), textures_(textures), folder_(folder), out_(out), warnings_(warnings)
    {
    }

    // Fills ref.program / programLength (and channel) for an input connected to a node.
    // isColor: the input is a colour (decides what "Auto" colour space means for files in the graph).
    void compile(const TextureRef& ref, bool isColor, GpuTexRef& gpu);

private:
    // One value in the program being built: an op, its inputs (other values or -1) and which
    // texture-coordinate context it runs in (0 = the surface's uv; tri-planar projections otherwise).
    struct Value
    {
        GpuShaderOp op;
        int inputs[kNodeInputs];
        int context;
    };
    struct UvContext
    {
        int axis;            // 1..3
        const ShaderNode* node; // the tri-planar node (scale, offset, rotation, space)
    };

    int visit(int node, int context, int depth);
    int addValue(const Value& v);
    void warn(const std::string& w);

    const std::vector<ShaderNode>& nodes_;
    TextureManager& textures_;
    std::string folder_;
    CompiledShaders& out_;
    std::vector<std::string>& warnings_;
    std::map<int, int> tableBase_; // node -> where its table starts in out_.table

    // Per program being compiled
    bool isColor_ = true;
    bool failed_ = false;
    std::vector<Value> values_;
    std::map<std::pair<int, int>, int> memo_; // (node, context) -> value
    std::vector<UvContext> contexts_;          // context id - 1 -> projection
};

} // namespace bv

#include "bv/postfx.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <thread>

namespace bv
{
namespace
{

PostBlend blendNamed(const std::string& n)
{
    if (n == "screen") return PostBlend::Screen;
    if (n == "multiply") return PostBlend::Multiply;
    if (n == "softlight") return PostBlend::SoftLight;
    if (n == "overlay") return PostBlend::Overlay;
    if (n == "normal") return PostBlend::Normal;
    if (n == "none") return PostBlend::None;
    return PostBlend::Add;
}

const char* blendName(PostBlend b)
{
    switch (b)
    {
    case PostBlend::Screen: return "screen";
    case PostBlend::Multiply: return "multiply";
    case PostBlend::SoftLight: return "softlight";
    case PostBlend::Overlay: return "overlay";
    case PostBlend::Normal: return "normal";
    case PostBlend::None: return "none";
    default: return "add";
    }
}

} // namespace

bool isLightPass(const std::string& key)
{
    static const char* kLight[] = {"diffuse_lighting", "gi", "specular_lighting", "reflections",
                                   "refractions", "sss", "emission", "background", "volume",
                                   // part of the SSS pass (a layer taken out and put back changed):
                                   "sss_scatter"};
    for (const char* k : kLight)
        if (key == k)
            return true;
    return false;
}

PostFxSettings parsePostFx(const std::string& text)
{
    PostFxSettings s;
    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line))
    {
        std::istringstream in(line);
        std::string what;
        if (!(in >> what))
            continue;
        // name value pairs (tint takes three numbers, source/blend/key a word)
        std::map<std::string, std::vector<std::string>> kv;
        std::string passKey;
        if (what == "pass")
            in >> passKey;
        if (what == "group")
        {
            int number = 0;
            if (in >> number && number > 0)
            {
                std::vector<std::string>& names = s.groups[number];
                std::string name;
                while (in >> name)
                    names.push_back(name);
            }
            continue;
        }
        if (what == "curve")
        {
            float v;
            s.grade.curve.clear();
            while (in >> v)
                s.grade.curve.push_back(v);
            continue;
        }
        std::string name;
        if (what == "post" || what == "exposure" || what == "guides")
        {
            float v = 0;
            in >> v;
            if (what == "post")
                s.enabled = v != 0;
            else if (what == "guides")
                s.guides = v != 0;
            else
            {
                // "exposure <stops> [on 0|1]": off keeps the value for when it's turned on again.
                std::string key;
                int on = 1;
                if (in >> key && key == "on")
                    in >> on;
                s.exposure = on ? v : 0.0f;
            }
            continue;
        }
        while (in >> name)
        {
            const int count = name == "tint" ? 3 : 1;
            for (int i = 0; i < count; ++i)
            {
                std::string v;
                if (in >> v)
                    kv[name].push_back(v);
            }
        }
        auto f = [&](const char* n, float fallback) {
            auto it = kv.find(n);
            return it == kv.end() || it->second.empty() ? fallback : float(std::atof(it->second[0].c_str()));
        };
        auto word = [&](const char* n, const std::string& fallback) {
            auto it = kv.find(n);
            return it == kv.end() || it->second.empty() ? fallback : it->second[0];
        };
        auto tint = [&](float* t) {
            auto it = kv.find("tint");
            if (it != kv.end() && it->second.size() == 3)
                for (int c = 0; c < 3; ++c)
                    t[c] = float(std::atof(it->second[size_t(c)].c_str()));
        };
        if (what == "pass" && !passKey.empty())
        {
            PostPass p;
            p.key = passKey;
            p.group = int(f("group", 0));
            p.on = f("on", 1) != 0;
            p.blend = blendNamed(word("blend", "add"));
            p.amount = f("amount", 1);
            p.blur = f("blur", 0);
            p.depthBlur = f("depthBlur", 0);
            p.chroma = f("chroma", 0);
            p.edgeAware = f("edgeAware", 1) != 0;
            p.distanceBlur = f("distanceBlur", 0);
            p.dispersion = f("dispersion", 0);
            p.bendBlur = f("bendBlur", 0);
            p.bumpFollow = f("bumpFollow", 0);
            p.highlights = f("highlights", 0);
            p.holdStrength = f("holdStrength", 0);
            p.spread = f("spread", 0);
            p.depthNear = f("depthNear", 0);
            p.depthFar = f("depthFar", 0);
            p.invert = f("invert", 0) != 0;
            p.envBlack = f("envBlack", 0) != 0;
            tint(p.tint);
            s.passes.push_back(p);
        }
        else if (what == "diffusion")
        {
            auto& d = s.diffusion;
            d.on = f("on", 1) != 0;
            d.mode = int(f("mode", 0));
            d.intensity = f("intensity", d.intensity);
            d.radius = f("radius", d.radius);
            d.falloff = int(f("falloff", float(d.falloff)));
            d.threshold = f("threshold", d.threshold);
            d.source = word("source", "beauty");
        }
        else if (what == "glow")
        {
            auto& g = s.glow;
            g.on = f("on", 1) != 0;
            g.intensity = f("intensity", g.intensity);
            g.threshold = f("threshold", g.threshold);
            g.softness = f("softness", g.softness);
            g.radius = f("radius", g.radius);
            tint(g.tint);
            g.source = word("source", "beauty");
        }
        else if (what == "dof")
        {
            s.dof.on = f("on", 1) != 0;
            s.dof.focus = f("focus", s.dof.focus);
            s.dof.strength = f("strength", s.dof.strength);
            s.dof.maxBlur = f("maxBlur", s.dof.maxBlur);
            s.dof.focusObject = word("focusObject", "");
            if (s.dof.focusObject == "-")
                s.dof.focusObject.clear();
            s.dof.blades = int(f("blades", 0));
            s.dof.rotation = f("rotation", 0);
            s.dof.boost = f("boost", 0);
            s.dof.boostThreshold = f("boostThreshold", 1);
        }
        else if (what == "motion")
        {
            s.motion.on = f("on", 1) != 0;
            s.motion.shutter = f("shutter", s.motion.shutter);
            s.motion.samples = std::max(2, int(f("samples", float(s.motion.samples))));
        }
        else if (what == "chroma")
        {
            s.chroma.on = f("on", 1) != 0;
            s.chroma.amount = f("amount", s.chroma.amount);
        }
        else if (what == "grade")
        {
            auto& g = s.grade;
            g.on = f("on", 1) != 0;
            g.temperature = f("temperature", 0);
            g.tint = f("tint", 0);
            g.contrast = f("contrast", 1);
            g.saturation = f("saturation", 1);
            g.highlights = f("highlights", 0);
            g.shadows = f("shadows", 0);
        }
        else if (what == "levels")
        {
            auto& g = s.grade;
            g.inBlack = f("inBlack", 0);
            g.inWhite = f("inWhite", 1);
            g.gamma = f("gamma", 1);
            g.outBlack = f("outBlack", 0);
            g.outWhite = f("outWhite", 1);
        }
        else if (what == "render")
            s.renderAllPasses = f("all", 1) != 0;
        else if (what == "vignette")
        {
            s.vignette.on = f("on", 1) != 0;
            s.vignette.amount = f("amount", s.vignette.amount);
            s.vignette.softness = f("softness", s.vignette.softness);
        }
    }
    return s;
}

std::string postFxText(const PostFxSettings& s)
{
    std::ostringstream o;
    o << "post " << (s.enabled ? 1 : 0) << "\n";
    o << "exposure " << s.exposure << "\n";
    for (const auto& [number, names] : s.groups)
    {
        o << "group " << number;
        for (const std::string& n : names)
            o << " " << n;
        o << "\n";
    }
    for (const PostPass& p : s.passes)
        o << "pass " << p.key << " group " << p.group << " on " << (p.on ? 1 : 0) << " blend " << blendName(p.blend) << " amount " << p.amount
          << " blur " << p.blur << " depthBlur " << p.depthBlur << " chroma " << p.chroma << " edgeAware "
          << (p.edgeAware ? 1 : 0) << " distanceBlur " << p.distanceBlur << " dispersion " << p.dispersion << " bendBlur " << p.bendBlur
          << " bumpFollow " << p.bumpFollow << " highlights " << p.highlights << " holdStrength " << p.holdStrength << " spread " << p.spread << " depthNear " << p.depthNear
          << " depthFar " << p.depthFar << " invert " << (p.invert ? 1 : 0) << " envBlack " << (p.envBlack ? 1 : 0) << " tint "
          << p.tint[0] << " " << p.tint[1] << " " << p.tint[2] << "\n";
    const auto& d = s.diffusion;
    o << "diffusion on " << d.on << " mode " << d.mode << " intensity " << d.intensity << " radius " << d.radius
      << " falloff " << d.falloff << " threshold " << d.threshold << " source " << d.source << "\n";
    const auto& g = s.glow;
    o << "glow on " << g.on << " intensity " << g.intensity << " threshold " << g.threshold << " softness " << g.softness
      << " radius " << g.radius << " tint " << g.tint[0] << " " << g.tint[1] << " " << g.tint[2] << " source " << g.source
      << "\n";
    o << "dof on " << s.dof.on << " focus " << s.dof.focus << " strength " << s.dof.strength << " maxBlur "
      << s.dof.maxBlur << " focusObject " << (s.dof.focusObject.empty() ? "-" : s.dof.focusObject) << " blades "
      << s.dof.blades << " rotation " << s.dof.rotation << " boost " << s.dof.boost << " boostThreshold "
      << s.dof.boostThreshold << "\n";
    const auto& gr = s.grade;
    o << "grade on " << gr.on << " temperature " << gr.temperature << " tint " << gr.tint << " contrast " << gr.contrast
      << " saturation " << gr.saturation << " highlights " << gr.highlights << " shadows " << gr.shadows << "\n";
    o << "levels inBlack " << gr.inBlack << " inWhite " << gr.inWhite << " gamma " << gr.gamma << " outBlack "
      << gr.outBlack << " outWhite " << gr.outWhite << "\n";
    if (!gr.curve.empty())
    {
        o << "curve";
        for (float v : gr.curve)
            o << " " << v;
        o << "\n";
    }
    o << "render all " << (s.renderAllPasses ? 1 : 0) << "\n";
    o << "guides " << (s.guides ? 1 : 0) << "\n";
    o << "motion on " << s.motion.on << " shutter " << s.motion.shutter << " samples " << s.motion.samples << "\n";
    o << "chroma on " << s.chroma.on << " amount " << s.chroma.amount << "\n";
    o << "vignette on " << s.vignette.on << " amount " << s.vignette.amount << " softness " << s.vignette.softness << "\n";
    return o.str();
}

bool passAdjusted(const PostPass& p)
{
    return p.on && p.blend != PostBlend::None && (p.blend != PostBlend::Add || p.amount != 1.0f || p.blur > 0.0f || p.depthBlur > 0.0f ||
                    p.chroma != 0.0f || p.distanceBlur > 0.0f || p.dispersion != 0.0f || p.bendBlur > 0.0f || p.bumpFollow > 0.0f || p.spread > 0.0f || p.tint[0] != 1.0f ||
                    p.tint[1] != 1.0f || p.tint[2] != 1.0f || !isLightPass(p.key));
}

std::vector<std::string> postFxNeededPasses(const PostFxSettings& s)
{
    std::vector<std::string> keys;
    auto add = [&](const std::string& k) {
        if (k != "beauty" && std::find(keys.begin(), keys.end(), k) == keys.end())
            keys.push_back(k);
    };
    if (!s.enabled)
        return keys;
    // (Depth, normals and the object ID come with every render: not passes.)
    for (const PostPass& p : s.passes)
        if (passAdjusted(p))
        {
            if (p.key != "depth") // (depth comes with every render)
                add(p.key);
            if ((p.distanceBlur > 0.0f || p.dispersion != 0.0f) && p.key == "refractions")
                add("refr_depth");
            if (p.holdStrength > 0.0f && (p.key == "reflections" || p.key == "specular_lighting"))
                add("refl_strength");
            if (p.bendBlur > 0.0f && p.key == "refractions")
                add("refr_vector");
            if (p.bumpFollow > 0.0f)
                add("normals_smooth"); // (Follow Bumps: bumped minus smooth normals = the bumps alone)
        }
    if (s.guides)
        for (const char* k : {"normals", "depth", "object_id", "refl_strength", "refr_depth", "refr_vector"})
            add(k);
    if (s.motion.on)
        add("motion_vectors");
    if (s.diffusion.on)
        add(s.diffusion.source);
    if (s.glow.on)
        add(s.glow.source);
    return keys;
}

} // namespace bv

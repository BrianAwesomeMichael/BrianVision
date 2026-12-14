#pragma once

#include <maya/MDagPath.h>
#include <maya/MIntArray.h>
#include <maya/MObject.h>

#include <string>
#include <vector>

class ClipGeometry
{
public:
    void read();
    bool active() const { return !rules_.empty(); }
    bool isCutter(const MDagPath& path) const;
    struct Result
    {
        MObject data;
        MObject mesh;
        float radius = 0.0f;
        bool fullyCut = false;
    };
    Result cut(const MDagPath& path, MIntArray& faceMaterials, std::vector<std::string>& warnings) const;

private:
    struct Rule
    {
        std::vector<std::string> receivers;
        std::vector<MDagPath> cutters;
        float radius = 0.0f;
        bool arnold = false;
        bool inclusive = true;
        std::string traceSet;
    };
    std::vector<Rule> rules_;
};

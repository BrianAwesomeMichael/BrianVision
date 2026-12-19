#pragma once
#include "mnode_gpu.h"
#include <mnode/package.h>
#include <memory>

namespace bv
{
// One material instance owns one numbers block, even when several use the same package.
class MNodeInstance
{
    struct Storage;
    std::unique_ptr<Storage> data;
public:
    explicit MNodeInstance(const std::string& file);
    ~MNodeInstance();
    bool current(const std::string& file) const;
    void apply(const std::vector<std::string>& settings);
    const MNodeProgram* device() const;
    uint32_t parts() const;
    mnode::Program reference() const;
    size_t numberCount() const;
    unsigned users(unsigned step) const;
    bool filtered() const;
    std::string instructions() const;
    void setCallable(unsigned index);
};
std::string mnodeSource(const std::string& instructions);
std::string compileMNode(const std::string& instructions);
}

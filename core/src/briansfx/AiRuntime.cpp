// Copied from the user's After Effects plug-in project: AfterEffects/DEV/Plugins/BriansEffects/shared/AiRuntime.cpp
// One change for BrianVision (marked BV): the runtime objects are never destroyed. Inside Maya their
// destructors ran at exit after onnxruntime.dll was gone and Maya quit with an error.
#include "AiRuntime.h"

#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <Windows.h>
#include <dxgi.h>

#define ORT_API_MANUAL_INIT // we load onnxruntime.dll ourselves and hand its API table to the C++ wrapper
#include "onnxruntime_cxx_api.h"

#include <list>
#include <memory>
#include <mutex>

#pragma comment(lib, "dxgi.lib")

namespace ai
{
namespace
{

// Models kept open per plug-in. Few: several big models in GPU memory slow each other down badly.
constexpr size_t kMaxModels = 2;

using AppendDmlFn = OrtStatus*(ORT_API_CALL*)(OrtSessionOptions*, int device_id);

struct Model
{
    std::wstring path;
    std::unique_ptr<Ort::Session> session;
    std::mutex runMutex;
    bool gpu = false;
    std::string device;
    std::vector<std::string> inputNames, outputNames;
    std::vector<int64_t> inputShape;
};

std::mutex gMutex; // guards everything below
std::wstring gRuntimePath;
bool gForceCpu = false;
bool gInitTried = false;
std::string gInitError;
Ort::Env* gEnv = nullptr; // BV: never deleted (see the top)
AppendDmlFn gAppendDml = nullptr;
// Most recently used first. shared_ptr so a render still using an evicted model finishes first.
std::list<std::shared_ptr<Model>>& gModels = *new std::list<std::shared_ptr<Model>>; // BV: never deleted

std::string Narrow(const std::wstring& w)
{
    std::string s;
    for (wchar_t c : w)
        s += c < 128 ? static_cast<char>(c) : '?';
    return s;
}

// Loads ONNX Runtime once. Caller holds gMutex.
bool InitRuntime(std::string& error)
{
    if (gInitTried)
    {
        error = gInitError;
        return gInitError.empty();
    }
    gInitTried = true;

    HMODULE ort = nullptr;
    if (!gRuntimePath.empty())
        ort = LoadLibraryExW(gRuntimePath.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    else if (!(ort = GetModuleHandleW(L"onnxruntime.dll")))
        ort = LoadLibraryW(L"onnxruntime.dll"); // After Effects' Support Files folder is searched first

    auto getBase = ort ? reinterpret_cast<const OrtApiBase*(ORT_API_CALL*)()>(GetProcAddress(ort, "OrtGetApiBase"))
                       : nullptr;
    const OrtApi* api = getBase ? getBase()->GetApi(ORT_API_VERSION) : nullptr;
    if (!api)
    {
        gInitError = ort ? "This onnxruntime.dll is older than 1.17" : "onnxruntime.dll not found (BrianVision's onnxruntime folder, or After Effects 2024+)";
        error = gInitError;
        return false;
    }
    Ort::InitApi(api);
    gAppendDml = reinterpret_cast<AppendDmlFn>(GetProcAddress(ort, "OrtSessionOptionsAppendExecutionProvider_DML"));

    try
    {
        // BRIANS_AI_VERBOSE=1 logs where every node runs (GPU vs CPU) - for troubleshooting speed.
        const bool verbose = GetEnvironmentVariableA("BRIANS_AI_VERBOSE", nullptr, 0) > 0;
        gEnv = new Ort::Env(verbose ? ORT_LOGGING_LEVEL_VERBOSE : ORT_LOGGING_LEVEL_ERROR, "BriansEffects"); // BV
    }
    catch (const Ort::Exception& e)
    {
        gInitError = e.what();
    }
    error = gInitError;
    return gInitError.empty();
}

// DirectML device index of the GPU with the most dedicated memory (skips virtual / software adapters,
// which on many machines - e.g. remote desktop tools - are adapter 0).
int BestAdapter(std::string& name)
{
    IDXGIFactory1* factory = nullptr;
    if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))))
        return 0;
    int best = 0;
    SIZE_T bestMem = 0;
    IDXGIAdapter1* adapter = nullptr;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
    {
        DXGI_ADAPTER_DESC1 desc;
        if (SUCCEEDED(adapter->GetDesc1(&desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
            desc.DedicatedVideoMemory > bestMem)
        {
            bestMem = desc.DedicatedVideoMemory;
            best = static_cast<int>(i);
            name = Narrow(desc.Description);
        }
        adapter->Release();
    }
    factory->Release();
    return best;
}

// Opens (and caches) a model, on the GPU when possible.
std::shared_ptr<Model> GetModel(const std::wstring& path, std::string& error)
{
    std::lock_guard<std::mutex> lock(gMutex);
    if (!InitRuntime(error))
        return nullptr;
    for (auto it = gModels.begin(); it != gModels.end(); ++it)
        if ((*it)->path == path)
        {
            auto model = *it;
            gModels.erase(it);
            gModels.push_front(model);
            return model;
        }

    if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES)
    {
        error = "Model file not found: " + Narrow(path);
        return nullptr;
    }
    while (gModels.size() >= kMaxModels) // make room first: never hold one more than the limit
        gModels.pop_back();

    auto model = std::make_shared<Model>();
    model->path = path;
    auto open = [&](bool gpu) {
        Ort::SessionOptions options;
        char opt[4] = {};
        const GraphOptimizationLevel level = GetEnvironmentVariableA("BRIANS_AI_OPT", opt, sizeof(opt)) > 0
            ? static_cast<GraphOptimizationLevel>(atoi(opt))
            : GraphOptimizationLevel::ORT_ENABLE_ALL;
        options.SetGraphOptimizationLevel(level);
        if (gpu)
        {
            options.DisableMemPattern(); // required by DirectML
            options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
            const int device = BestAdapter(model->device);
            if (OrtStatus* status = gAppendDml(options, device))
            {
                Ort::GetApi().ReleaseStatus(status);
                throw Ort::Exception("DirectML unavailable", ORT_FAIL);
            }
        }
        model->session = std::make_unique<Ort::Session>(*gEnv, path.c_str(), options);
        model->gpu = gpu;
    };

    try
    {
        try
        {
            if (!gAppendDml || gForceCpu)
                throw Ort::Exception("no DirectML", ORT_FAIL);
            open(true);
        }
        catch (const Ort::Exception&)
        {
            open(false); // CPU fallback
            model->device = "CPU";
        }
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i = 0; i < model->session->GetInputCount(); ++i)
            model->inputNames.push_back(model->session->GetInputNameAllocated(i, allocator).get());
        for (size_t i = 0; i < model->session->GetOutputCount(); ++i)
            model->outputNames.push_back(model->session->GetOutputNameAllocated(i, allocator).get());
        model->inputShape = model->session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    }
    catch (const Ort::Exception& e)
    {
        error = std::string("Could not load model: ") + e.what();
        return nullptr;
    }

    gModels.push_front(model);
    return model;
}

} // namespace

void SetRuntimePath(const std::wstring& path)
{
    std::lock_guard<std::mutex> lock(gMutex);
    gRuntimePath = path;
}

void SetForceCpu(bool cpu)
{
    std::lock_guard<std::mutex> lock(gMutex);
    gForceCpu = cpu;
}

std::wstring ModelPath(const wchar_t* file)
{
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
        reinterpret_cast<LPCWSTR>(&ModelPath), &self);
    wchar_t buf[MAX_PATH] = {};
    GetModuleFileNameW(self, buf, MAX_PATH);
    std::wstring dir(buf);
    dir.resize(dir.find_last_of(L"\\/") + 1);
    return dir + L"models\\" + file;
}

bool InputShape(const std::wstring& modelPath, std::vector<int64_t>& shape, std::string& error)
{
    const auto model = GetModel(modelPath, error);
    if (!model)
        return false;
    shape = model->inputShape;
    return true;
}

bool Run(const std::wstring& modelPath, const std::vector<const Tensor*>& inputs, std::vector<Tensor>& outputs,
    std::string& error, RunInfo* info)
{
    const auto model = GetModel(modelPath, error);
    if (!model)
        return false;
    if (inputs.size() != model->inputNames.size())
    {
        error = "Model expects " + std::to_string(model->inputNames.size()) + " inputs";
        return false;
    }

    try
    {
        const Ort::MemoryInfo cpu = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> in;
        std::vector<const char*> inNames, outNames;
        for (size_t i = 0; i < inputs.size(); ++i)
        {
            Tensor& t = const_cast<Tensor&>(*inputs[i]); // ORT wants non-const data; it doesn't write inputs
            in.push_back(Ort::Value::CreateTensor<float>(cpu, t.data.data(), t.data.size(), t.shape.data(), t.shape.size()));
            inNames.push_back(model->inputNames[i].c_str());
        }
        for (const std::string& n : model->outputNames)
            outNames.push_back(n.c_str());

        std::vector<Ort::Value> result;
        {
            std::lock_guard<std::mutex> lock(model->runMutex);
            result = model->session->Run(Ort::RunOptions{nullptr}, inNames.data(), in.data(), in.size(),
                outNames.data(), outNames.size());
        }
        outputs.resize(result.size());
        for (size_t i = 0; i < result.size(); ++i)
        {
            const auto shapeInfo = result[i].GetTensorTypeAndShapeInfo();
            outputs[i].shape = shapeInfo.GetShape();
            const float* p = result[i].GetTensorData<float>();
            outputs[i].data.assign(p, p + shapeInfo.GetElementCount());
        }
    }
    catch (const Ort::Exception& e)
    {
        error = std::string("Inference failed: ") + e.what();
        return false;
    }

    if (info)
    {
        info->gpu = model->gpu;
        info->device = model->device;
    }
    return true;
}

} // namespace ai

#pragma once
// Progress lines for batch renders (mayabatch / Render.exe / the farm), so a long wait doesn't look like a hang:
// prints `first` (if given) once `delay` seconds have passed, then "<still>, N s so far" every `every` seconds,
// until the object goes away. Lines go straight to the console from a helper thread (printf, flushed). Does
// nothing in interactive Maya.

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <string>
#include <thread>

#include <maya/MGlobal.h>

class Heartbeat
{
public:
    Heartbeat(std::string first, std::string still, double delay = 5.0, double every = 30.0)
    {
        if (MGlobal::mayaState() == MGlobal::kInteractive)
            return;
        thread_ = std::thread([this, first = std::move(first), still = std::move(still), delay, every] {
            const auto start = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(mutex_);
            if (wake_.wait_for(lock, std::chrono::duration<double>(delay), [this] { return done_; }))
                return;
            if (!first.empty())
            {
                std::printf("%s\n", first.c_str());
                std::fflush(stdout);
            }
            while (!wake_.wait_for(lock, std::chrono::duration<double>(every), [this] { return done_; }))
            {
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
                std::printf("%s, %.0f s so far\n", still.c_str(), s);
                std::fflush(stdout);
            }
        });
    }
    ~Heartbeat()
    {
        if (!thread_.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            done_ = true;
        }
        wake_.notify_all();
        thread_.join();
    }
    Heartbeat(const Heartbeat&) = delete;
    Heartbeat& operator=(const Heartbeat&) = delete;

private:
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool done_ = false;
};

#pragma once

#include <list>

#include "WorkerThread.h"

namespace SelfppCore
{

    class WorkerThreadPool
    {

    private:
        std::list<WorkerThread> mWorkerThreads;

    public:
        WorkerThreadPool(const unsigned int numThreads,
                         const std::vector<std::string> &states,
                         const std::vector<std::string> &startTypes,
                         const std::vector<std::string> &earlyDecisionTypes,
                         const std::string &transitionFile,
                         int numNodes,
                         int numRounds,
                         int numModels);
        ~WorkerThreadPool() = default;

        void startAll(const cpu_set_t &cpuSet);
        void stopAll();
        void joinAll();
        void dumpAllModels();
    };
}; // namespace SelfppCore

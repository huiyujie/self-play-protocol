#include "WorkerThreadPool.h"

namespace SelfppCore
{
    WorkerThreadPool::WorkerThreadPool(const unsigned int numThreads,
                                       const std::vector<std::string> &states,
                                       const std::vector<std::string> &startTypes,
                                       const std::vector<std::string> &earlyDecisionTypes,
                                       const std::string &transitionFile,
                                       int numNodes,
                                       int numRounds,
                                       int numModels)
    {
        int numModelsPerThread = numModels / numThreads;
        if (numModelsPerThread <= 1)
        {
            mWorkerThreads.emplace_back(0,
                                        states,
                                        startTypes,
                                        earlyDecisionTypes,
                                        transitionFile,
                                        numNodes,
                                        numRounds,
                                        numModels);
        }
        else
        {
            int numModelsPerLastThread = numModelsPerThread + numModels % numThreads;
            for (unsigned int i = 0; i < numThreads; i++)
            {
                int modelsPerThread = i == numThreads - 1 ? numModelsPerLastThread : numModelsPerThread;
                mWorkerThreads.emplace_back(i,
                                            states,
                                            startTypes,
                                            earlyDecisionTypes,
                                            transitionFile,
                                            numNodes,
                                            numRounds,
                                            modelsPerThread);
            }
        }
    }

    void WorkerThreadPool::startAll(const cpu_set_t &cpuSet)
    {
        for (auto &wrk : mWorkerThreads)
        {
            wrk.start();
        }

        if (CPU_COUNT(&cpuSet) != 0)
        {
            for (auto &wrk : mWorkerThreads)
            {
                wrk.setAffinity(cpuSet);
            }
        }
    }

    void WorkerThreadPool::stopAll()
    {
        for (auto &wrk : mWorkerThreads)
        {
            wrk.stop();
        }

        for (auto &wrk : mWorkerThreads)
        {
            wrk.join();
        }
    }

    void WorkerThreadPool::joinAll()
    {
        for (auto &wrk : mWorkerThreads)
        {
            wrk.join();
        }
    }

    void WorkerThreadPool::dumpAllModels()
    {
        int start = 0;
        for (auto &wrk : mWorkerThreads)
        {
            start += wrk.dumpAllExistingModels(start);
        }
    }
}; // namespace SelfppCore
#pragma once

#include <thread>
#include <exception>
#include <iostream>
#include <string>
#include <vector>
#include <verifier.h>

namespace SelfppCore
{
    class WorkerThread
    {
    private:
        std::thread mThread;
        int mIndex;
        const std::vector<std::string> mStates;
        const std::vector<std::string> mStartTypes;
        const std::vector<std::string> mEarlyDecisionTypes;
        const std::string mTransitionFile;
        const int mNumNodes;
        const int mNumRounds;
        const int mNumModels;
        std::unique_ptr<SMVerifier> mVer;

        /*
         * Maximum pthread name is 16 characters, including null.
         * See pthread_setname_np(3)
         */
        char mName[16];

        /*
         * To effectively call native thread termination function
         * (e.g. pthread_cancel), we need to save the native handle
         * before calling std::thread::join()
         *
         * Refer to https://www.bo-yang.net/2017/11/19/cpp-kill-detached-thread
         */
        pthread_t mNativeHandler;

    public:
        WorkerThread(unsigned int index,
                     const std::vector<std::string> &states,
                     const std::vector<std::string> &startTypes,
                     const std::vector<std::string> &earlyDecisionTypes,
                     const std::string &transitionFile,
                     int numNodes,
                     int numRounds,
                     int numModels);
        ~WorkerThread() = default;

        void start();
        void stop();
        void join();
        void setAffinity(const cpu_set_t &cpuSet);
        int dumpAllExistingModels(int start);

    private:
        void setName();
    };
} // namespace SelfppCore

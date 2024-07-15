#include "WorkerThread.h"

namespace SelfppCore
{

    WorkerThread::WorkerThread(unsigned int index,
                               const std::vector<std::string> &states,
                               const std::vector<std::string> &startTypes,
                               const std::vector<std::string> &earlyDecisionTypes,
                               const std::string &transitionFile,
                               int numNodes,
                               int numRounds,
                               int numModels)
        : mIndex(index)
        , mStates(states)
        , mStartTypes(startTypes)
        , mEarlyDecisionTypes(earlyDecisionTypes)
        , mTransitionFile(transitionFile)
        , mNumNodes(numNodes)
        , mNumRounds(numRounds)
        , mNumModels(numModels)
    {
        int n = snprintf(mName, sizeof(mName), "verify-%u", mIndex);
        if (n < 0 || static_cast<size_t>(n) >= sizeof(mName))
        {
            mName[0] = '\0';
        }
        mVer = std::make_unique<SMVerifier>(mStates, mNumNodes, "node_dependent");
    }

    void WorkerThread::start()
    {
        mThread = std::thread([this]()
                              {
                                  // Set thread name
                                  this->setName();

                                  mVer->add_transitions(mVer->read_from_transitions_file(mTransitionFile, 1));
                                  mVer->assert_protocol("distributed_locking", mNumRounds, mStartTypes, std::vector<std::string>(), mEarlyDecisionTypes);
                                  mVer->get_models_with_random_constraint(mNumModels);
                                  mVer->remove_transitions();
                              });

        mNativeHandler = mThread.native_handle();
    }

    void WorkerThread::stop()
    {
        pthread_cancel(mNativeHandler);
    }

    void WorkerThread::join()
    {
        this->mThread.join();
    }

    void WorkerThread::setAffinity(const cpu_set_t &cpuSet)
    {
        pthread_setaffinity_np(mThread.native_handle(), sizeof(cpu_set_t), &cpuSet);
    }

    void WorkerThread::setName()
    {
        pthread_setname_np(pthread_self(), mName);
    }

    int WorkerThread::dumpAllExistingModels(int start)
    {
        bool skipFirst = mIndex == 0 ? false : true;
        return mVer->print_existing_models(start, skipFirst);
    }
} // namespace SelfppCore

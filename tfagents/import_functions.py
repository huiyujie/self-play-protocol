
def import_driver(protocol):
    if protocol == "atomic_commit":
        from tfagents.atomic_commit.AtomicCommitSM_driver import collect_data
    if protocol == "distributed_locking":
        from distributed_locking.DistributedLocking_driver import collect_data
    if protocol == "counter":
        from simple_counter.Counter_driver import collect_data
    if protocol == "math":
        from math_func.Math_driver import collect_data
    if protocol == "primary_backup":
        from primary_backup.PrimaryBackup_driver import collect_data
    return collect_data

def import_verifier(protocol):
    if protocol == "atomic_commit":
        from tfagents.atomic_commit.eval import verify as verify
    if protocol == "distributed_locking":
        from distributed_locking.eval import informal_verify as verify
    if protocol == "counter":
        from simple_counter.eval import informal_verify as verify
    if protocol == "math":
        from math_func.eval import informal_verify as verify
    return verify


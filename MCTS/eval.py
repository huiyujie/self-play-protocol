import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
print(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import List
from action_freezer import ActionFreezer
from informal_verifier import Verifier, informal_verify
from primary_backup.generate_combs import PBInfo, generate_all_combs
from utils import parse_arg


def evaluate(opt, verifier):
    all_combs_id = range(len(verifier.all_combs))
    if opt.test_id is not None:
        test_list = [opt.test_id]
    else:
        test_list = all_combs_id
    pass_all, failed_cases = informal_verify(
        opt,
        opt.load_dir,
        verifier,
        verifier.all_combs,
        test_list,
        verifier.num_process,
        is_testall=True,
        is_log=False,
        is_verbose=opt.verbose,
    )
    return pass_all, failed_cases


def main():
    opt = parse_arg()
    print(opt)

    all_combs: List[PBInfo] = generate_all_combs(opt.players, opt.rounds)
    freezer = ActionFreezer(opt.protocol, enable_freeze=opt.freeze)
    v = Verifier(1, all_combs, freezer)
    pass_all, failed_cases = evaluate(opt, v)
    print(f"pass_all: {pass_all}")
    print(f"failed_cases: {len(failed_cases)}")
    if opt.verbose:
        for case in failed_cases:
            print(case)


if __name__ == "__main__":
    main()

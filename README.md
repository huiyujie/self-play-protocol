# Train a distributed protocol
## Steps
Give example to train a new protocol (Take primary backup as an example)
1. Create a folder with the protocol name (e.g., atomic_commit, or primary_backup)
2. Define necessary functions:
    1. PrimaryBackupEnv.py: Inherited from tfagent environment and reward function
    2. PrimaryBackup.py: customized reset and step function for multiple agents, and insert failure
    3. PrimaryBackup_driver.py: collect training data
3. Register new protocol in *import_functions.py*

## Training
Example to train an atomic commit protocol with 3 processes with 2 failures. 
```
cd MCTS
python main.py --players 3 --round 3 --protocol atomic_commit --model_type transformer --fix 1 --pre_train 5 --interval 5 --save_dir ../chkpt/ac_3n_3r
```


# Verify trained protocol
## Customized verifier
Implemented in **informal_verifier.py**, to test all cases:
```
python informal_verifier.py --players 3 --round 3 --protocol atomic_commit --load_dir chkpt/ac_3n_3r --model_type transformer --verbose 1 
```
To test one specific case:
```
python informal_verifier.py --players 3 --round 3 --protocol atomic_commit --load_dir chkpt/ac_3n_3r --model_type transformer --verbose 1 --test_id xxx
```
## Z3 CPP Verifier
Implemented under cpp_verfier/
### Steps to build and run
1. Install [z3](https://github.com/Z3Prover/z3)
2. Build cpp verifier
    ```
    cd cpp_verifier
    mkdir build && cd build
    cmake -DZ3_HOME=~/z3-install ../ (specify your z3 installed path)
    make -j8
    ```
3. Run verifier
    ```
    ./run_verify -t ../../transition_lists/pb_3p.txt -r 2 -n 3 -p primary_backup
    ```

## Tests
### Unit Tests (More tests are coming)
All test files are located at `root/tests/`

Run all tests: 

`python MCTS/tests/test_environment.py`

or

`python -m unittest discover tests`

Run specific test file: 

`python -m unittest tests/test_PrimaryBackup.py`
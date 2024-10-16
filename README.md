# Train a distributed protocol
## Steps
Give example to train a new protocol (Take primary backup as an example)
1. Create a folder with the protocol name (e.g., atomic_commit, or primary_backup)
2. Define necessary functions:
    1. PrimaryBackupEnv.py: Inherited from tfagent environment and reward function
    2. PrimaryBackup.py: customized reset and step function for multiple agents, and insert failure
    3. PrimaryBackup_driver.py: collect training data
3. Register new protocol in *import_functions.py*

## Training steps
### Phase-1
Randomly get training data
### Phase-2
Training data consists of half random data and half failed data

# Verify trained protocol
## Customized verifier
Implemented in **informal_verifier.py**, to test all cases:
```
python informal_verifier.py --players 3 --protocol primary_backup --load_dir chkpt/pb_3p_v3.4 
```
To test one specific case:
```
python informal_verifier.py --players 3 --protocol primary_backup --load_dir chkpt/pb_3p_v3.4 --test_id xxxx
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

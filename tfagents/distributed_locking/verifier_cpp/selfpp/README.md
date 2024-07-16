# Version note from Chang

This newest cpp verifier as of July 2024 introduces functionalities for finding multiple counterexamples and finding a large number of counterexamples in parallel. New modes can be selected via command line flags.

# Pre-condition

Require Ubuntu 20.04 or higher.

# Set up environment for development

~~~~{.bash}
$ sudo apt-get update -o Acquire::Check-Valid-Until=false && \
    sudo apt-get --no-install-recommends install -y \
    -o Acquire::Check-Valid-Until=false \
    apt-transport-https \
    apt-utils \
    automake \
    build-essential \
    bison \
    bzip2 \
    ccache \
    cmake \
    ca-certificates \
    curl \
    cppcheck \
    default-jdk \
    default-jre \
    git \
    gcc \
    gdb \
    g++ \
    libboost-all-dev \
    libc-ares-dev \
    libc-ares2 \
    libcurl4-openssl-dev \
    libevent-dev \
    libgtest-dev \
    libre2-dev \
    libssl-dev \
    libpcre3-dev \
    libperl-dev \
    locales \
    ninja-build \
    openssl \
    python3 \
    python3-dev \
    python3-pip \
    python3-virtualenv \
    python3-venv \
    python3-wheel \
    m4 \
    make \
    pkg-config \
    tar \
    sudo \
    uuid-dev \
    vim \
    wget \
    zlib1g-dev
~~~~

~~~~{.bash}
$ pip3 install auditwheel
$ pip3 install patchelf
$ pip3 install delocate
~~~~

Following up [z3 repository](https://github.com/Z3Prover/z3/blob/master/README-CMake.md) to build and install the `z3 solver`.
~~~
python scripts/mk_make.py --prefix=/home/leo
cd build
make
make install
~~~
# To build the Python extension

- Windows
~~~~{.bash}
cd SelfppPythonBindings
python build_windows.py
~~~~

- Linux
~~~~{.bash}
cd SelfppPythonBindings
python build_linux.py
~~~~

On Python 3.8, we need to do a workaround as below

~~~~{.bash}
cd SelfppPythonBindings
export SELFPP_PYTHON_BINDINGS_DIR=`pwd`
python build_linux.py
~~~~

- MacOS
~~~~{.bash}
cd SelfppPythonBindings
python build_macos.py
~~~~

The build output is found in `wheelhouse/`.
The build output is a Python wheel that contains the extension module with `SelfppCore` linked into it and its `z3 solver` dependencies.
It can be installed with `pip` or its contents can be unzipped.

- To install the wheel file

~~~~{.bash}
$ pip3 install wheelhouse/selfpp-*.whl
~~~~

To run the example

~~~~{.bash}
cd example
python3 verify_dl.py
~~~~

- To uninstall the wheel file

~~~~{.bash}
$ pip3 uninstall wheelhouse/selfpp-*.whl
~~~~

# Build and test SelfppCore separately

~~~~{.bash}
cd SelfppCore
mkdir build
cd build
cmake ../ or cmake -DZ3_HOME=~/yujie/install/z3-install  ../
make
cp ../../data/* .
./verify_dl
~~~~

## Dump the first "M" models in parallel example

~~~~{.bash}
$ ./verify_dl -n 11 -m 3 -d 200
~~~~

Assume that your machine has 10 CPU cores and you want to get 200 counterexamples, parallel mode will create 10 threads running in parallel, each thread try to find out 20 counterexamples.

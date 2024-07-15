#include <pybind11/pybind11.h>
#include "wrapper_header_collection.h"
namespace py = pybind11;

#include "verifier.cppwg.h"

PYBIND11_MODULE(selfpp, m)
{
    register_TransitionInput_class(m);
    register_SMVerifier_class(m);
}
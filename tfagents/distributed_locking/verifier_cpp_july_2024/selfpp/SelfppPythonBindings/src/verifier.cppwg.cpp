#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "wrapper_header_collection.h"

#include "verifier.cppwg.h"

namespace py = pybind11;
PYBIND11_DECLARE_HOLDER_TYPE(T, std::shared_ptr<T>);
typedef ::std::string _std_string;

void register_TransitionInput_class(py::module &m) {
py::class_<TransitionInput, std::shared_ptr<TransitionInput>>(m, "TransitionInput")
        .def(py::init<::std::vector<std::string, std::allocator<std::string>> const&, ::std::string const&, int>(), py::arg("_combs"), py::arg("_edge"), py::arg("_id") = 0)
        ;
}

void register_SMVerifier_class(py::module &m) {
py::class_<SMVerifier, std::shared_ptr<SMVerifier>>(m, "SMVerifier")
        .def(py::init<::std::vector<std::string, std::allocator<std::string>> const&, int, ::std::string const&>(), py::arg("states"), py::arg("numNode"), py::arg("mode") = "node_independent")
        .def(
            "read_from_transitions_file",
            (::std::vector<std::shared_ptr<SelfppCore::TransitionInput>, std::allocator<std::shared_ptr<SelfppCore::TransitionInput>>>(SMVerifier::*)(::std::string const&, int)) &SMVerifier::read_from_transitions_file,
            " ", py::arg("path"), py::arg("mode") = 0)
        .def(
           "add_transitions",
           (void(SMVerifier::*)(::std::vector<std::shared_ptr<SelfppCore::TransitionInput>, std::allocator<std::shared_ptr<SelfppCore::TransitionInput>>> const&)) &SMVerifier::add_transitions,
           " ", py::arg("transitions"))
        .def(
            "remove_transitions",
            (void(SMVerifier::*)()) &SMVerifier::remove_transitions,
            " " )
        .def(
            "assert_protocol",
            (void(SMVerifier::*)(::std::string const&, int, ::std::vector<std::string, std::allocator<std::string>> const&, ::std::vector<std::string, std::allocator<std::string>> const&, ::std::vector<std::string, std::allocator<std::string>> const&, ::std::string const&)) &SMVerifier::assert_protocol,
            " ", py::arg("propertyFnName"), py::arg("phases"), py::arg("startTypes"), py::arg("lostTypes"), py::arg("earlyDecisionTypes"), py::arg("protoConstraintFnName") = "")
        .def(
            "verify",
            (bool(SMVerifier::*)()) &SMVerifier::verify,
            " " )
        .def(
            "verify_nolog",
            (bool(SMVerifier::*)()) &SMVerifier::verify_nolog,
            " " )
        .def(
            "dump_models",
            (void(SMVerifier::*)(int)) &SMVerifier::dump_models,
            " ", py::arg("num_limit_models") = 2)
        ;
}

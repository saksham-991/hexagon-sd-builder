#pragma once
#include <cstdint>
#include <string>

namespace qnn_wrapper_api {
struct GraphInfo;
}

// Builds GraphInfo_t for a context binary without the QNN system library,
// using static IO specs for the SD1.5 model package.
// Returns false on OOM or unknown model file.
bool sd_build_graphs_info(const std::string &binaryPath,
                          qnn_wrapper_api::GraphInfo ***graphsInfo,
                          uint32_t *graphsCount);

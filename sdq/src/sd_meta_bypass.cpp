// Constructs QNN graph metadata for the SD1.5 context binaries without using
// libQnnSystem (the bundled one is older than the binaries).
//
// Specs come from the model package metadata (graph name "model") and the
// StableDiffusionOnDevice tensor layouts:
//   unet.bin        in:  sample [1,h,w,4] f32, timestamp [1280] f32, text_embedding [1,77,768] f32
//                   out: output [1,h,w,4] f32
//   vae_decoder.bin in:  input [1,h,w,4] f32
//                   out: output [1,8h,8w,3] f32
#include "sd_meta_bypass.h"

#include <cstdlib>
#include <cstring>

#include "QnnTypes.h"
#include "QnnWrapperUtils.hpp"

namespace {

struct TensorSpec {
    const char *name;
    Qnn_TensorType_t type;
    uint32_t dims[4];
    uint32_t rank;
};

Qnn_Tensor_t make_tensor(const TensorSpec &spec) {
    Qnn_Tensor_t t = QNN_TENSOR_INIT;
    t.version      = QNN_TENSOR_VERSION_1;
    t.v1.name      = const_cast<char *>(spec.name);
    t.v1.type      = spec.type;
    t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    t.v1.dataType  = QNN_DATATYPE_FLOAT_32;
    t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
    t.v1.quantizeParams.scaleOffsetEncoding.scale = 1.0f;
    t.v1.quantizeParams.scaleOffsetEncoding.offset = 0;
    t.v1.rank = spec.rank;
    t.v1.dimensions = (uint32_t *) calloc(spec.rank, sizeof(uint32_t));
    memcpy(t.v1.dimensions, spec.dims, spec.rank * sizeof(uint32_t));
    return t;
}

int env_int(const char *name, int def) {
    const char *v = getenv(name);
    return v ? atoi(v) : def;
}

} // namespace

bool sd_build_graphs_info(const std::string &binaryPath,
                          qnn_wrapper_api::GraphInfo ***graphsInfo,
                          uint32_t *graphsCount) {
    const int lat_h = env_int("SD_LATENT_H", 64);
    const int lat_w = env_int("SD_LATENT_W", 64);
    const bool is_vae = binaryPath.find("vae") != std::string::npos;

    TensorSpec inputs[3];
    TensorSpec outputs[1];
    uint32_t n_in  = 0;
    uint32_t n_out = 1;

    if (is_vae) {
        inputs[0] = {"input", QNN_TENSOR_TYPE_APP_WRITE, {(uint32_t) 1, (uint32_t) lat_h, (uint32_t) lat_w, 4}, 4};
        n_in = 1;
        outputs[0] = {"output", QNN_TENSOR_TYPE_APP_READ, {(uint32_t) 1, (uint32_t) lat_h * 8, (uint32_t) lat_w * 8, 3}, 4};
    } else {
        inputs[0] = {"sample", QNN_TENSOR_TYPE_APP_WRITE, {(uint32_t) 1, (uint32_t) lat_h, (uint32_t) lat_w, 4}, 4};
        inputs[1] = {"timestamp", QNN_TENSOR_TYPE_APP_WRITE, {1280, 1, 1, 1}, 1};
        inputs[2] = {"text_embedding", QNN_TENSOR_TYPE_APP_WRITE, {1, 77, 768, 1}, 3};
        n_in = 3;
        outputs[0] = {"output", QNN_TENSOR_TYPE_APP_READ, {(uint32_t) 1, (uint32_t) lat_h, (uint32_t) lat_w, 4}, 4};
    }

    auto *arr = (qnn_wrapper_api::GraphInfo_t **) calloc(1, sizeof(void *));
    if (!arr) return false;
    arr[0] = (qnn_wrapper_api::GraphInfo_t *) calloc(1, sizeof(qnn_wrapper_api::GraphInfo_t));
    if (!arr[0]) return false;

    arr[0]->graph = nullptr;
    arr[0]->graphName = strdup("model");
    arr[0]->numInputTensors = n_in;
    arr[0]->numOutputTensors = n_out;
    arr[0]->inputTensors = (Qnn_Tensor_t *) calloc(n_in, sizeof(Qnn_Tensor_t));
    arr[0]->outputTensors = (Qnn_Tensor_t *) calloc(n_out, sizeof(Qnn_Tensor_t));
    for (uint32_t i = 0; i < n_in; ++i) arr[0]->inputTensors[i] = make_tensor(inputs[i]);
    for (uint32_t i = 0; i < n_out; ++i) arr[0]->outputTensors[i] = make_tensor(outputs[i]);

    *graphsInfo = arr;
    *graphsCount = 1;
    return true;
}

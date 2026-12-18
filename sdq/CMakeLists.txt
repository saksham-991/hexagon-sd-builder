cmake_minimum_required(VERSION 3.18)
project(sdq CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# SD_ROOT points at app/src/main/cpp of the StableDiffusionOnDevice checkout.
if(NOT DEFINED SD_ROOT)
    message(FATAL_ERROR "pass -DSD_ROOT=<path to app/src/main/cpp>")
endif()

set(OVL ${CMAKE_CURRENT_SOURCE_DIR})
set(QU ${SD_ROOT}/include/qnnUtils_8550)

include_directories(
        ${OVL}/include
        ${SD_ROOT}/include
        ${SD_ROOT}/include/utils
        ${QU}
        ${QU}/Utils
        ${QU}/Log
        ${QU}/PAL/include
        ${QU}/WrapperUtils
        ${SD_ROOT}/qnn_8550/include/QNN
)

add_definitions(-DUSE_DL_QCOM -DQCOM_VERSION="8550")

set(SDQ_SOURCES
        ${OVL}/main.cpp
        ${SD_ROOT}/src/QnnSampleApp.cpp
        ${SD_ROOT}/src/qcom/QCOMModel.cpp
        ${SD_ROOT}/src/qcom/time_all.cpp
        ${SD_ROOT}/src/diffusion_solver.cpp
        ${SD_ROOT}/src/prompt_solver.cpp
        ${SD_ROOT}/src/models/UNet.cpp
        ${SD_ROOT}/src/models/TextEncoderModel.cpp
        ${SD_ROOT}/src/models/DecoderModel.cpp
        ${SD_ROOT}/src/scheduler/scheduler_dpmpp_2m.cpp
        ${SD_ROOT}/src/utils/utils_file.cpp
        ${SD_ROOT}/src/utils/utils_tokenizer.cpp
        ${SD_ROOT}/src/utils/utils_vec.cpp
        ${QU}/PAL/src/common/StringOp.cpp
        ${QU}/PAL/src/linux/Directory.cpp
        ${QU}/PAL/src/linux/DynamicLoading.cpp
        ${QU}/PAL/src/linux/FileOp.cpp
        ${QU}/PAL/src/linux/Path.cpp
        ${QU}/Log/Logger.cpp
        ${QU}/Log/LogUtils.cpp
        ${QU}/Utils/DataUtil.cpp
        ${QU}/Utils/DynamicLoadUtil.cpp
        ${QU}/Utils/IOTensor.cpp
        ${QU}/Utils/QnnSampleAppUtils.cpp
        ${QU}/WrapperUtils/QnnWrapperUtils.cpp
)

add_executable(sdq ${SDQ_SOURCES})
target_compile_options(sdq PRIVATE -include sstream -include cassert)
target_link_libraries(sdq log)

install(TARGETS sdq RUNTIME DESTINATION bin)

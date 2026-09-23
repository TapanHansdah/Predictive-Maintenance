set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "" CACHE PATH "ONNX Runtime installation prefix")

find_package(nlohmann_json CONFIG REQUIRED)
find_path(
    ONNXRUNTIME_INCLUDE_DIR
    onnxruntime_cxx_api.h
    HINTS "${ONNXRUNTIME_ROOT}/include"
    PATH_SUFFIXES onnxruntime
    REQUIRED
)
find_library(
    ONNXRUNTIME_LIBRARY
    NAMES onnxruntime
    HINTS "${ONNXRUNTIME_ROOT}/lib"
    REQUIRED
)

add_executable(rul_infer src/main.cpp)
target_include_directories(rul_infer PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(
    rul_infer
    PRIVATE
        "${ONNXRUNTIME_LIBRARY}"
        nlohmann_json::nlohmann_json
)

if(WIN32)
    find_file(
        ONNXRUNTIME_DLL
        onnxruntime.dll
        HINTS "${ONNXRUNTIME_ROOT}/bin" "${ONNXRUNTIME_ROOT}/lib"
        REQUIRED
    )
    add_custom_command(
        TARGET rul_infer
        POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_DLL}"
            "$<TARGET_FILE_DIR:rul_infer>"
    )
    find_file(
        ONNXRUNTIME_PROVIDERS_DLL
        onnxruntime_providers_shared.dll
        HINTS "${ONNXRUNTIME_ROOT}/bin" "${ONNXRUNTIME_ROOT}/lib"
    )
    if(ONNXRUNTIME_PROVIDERS_DLL)
        add_custom_command(
            TARGET rul_infer
            POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_PROVIDERS_DLL}"
                "$<TARGET_FILE_DIR:rul_infer>"
        )
    endif()
endif()

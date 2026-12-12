if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "The MACA backend currently supports Linux only")
endif()

if(NOT "${SHIM_SOFTLINK}" STREQUAL "OFF")
    message(FATAL_ERROR "MACA does not support shim symlinks. Use `make maca SHIM_SOFTLINK=OFF` or configure with `-DSHIM_SOFTLINK=OFF`, and use LD_PRELOAD at runtime.")
endif()

add_hal_lib(maca)
add_shim_lib(maca)

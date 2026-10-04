// debug_access.hpp
//
// Plain-words explanation: in a "debug" build we want every std::vector
// access to be bounds-checked (so a mistake throws a clear exception
// instead of silently reading/writing past the end of memory, which is
// undefined behaviour and can corrupt results or crash randomly). In a
// "release" build we want the fast, unchecked `operator[]` because the
// bounds check costs a little time and release builds are for speed.
//
// VEC_AT(container, index) picks the right one automatically, based on
// whether DEBUG_BOUNDS_CHECK was defined on the compiler command line.
// build_debug.sh defines it; build.sh (the fast release build) does not.
#pragma once

#ifdef DEBUG_BOUNDS_CHECK
    #define VEC_AT(container, index) ((container).at((index)))
#else
    #define VEC_AT(container, index) ((container)[(index)])
#endif

#pragma once
#include <cassert>
#include <sstream>
#include "QNN/QnnCommon.h"
// Runtime libs extracted from Local Dream are core API 2.29; pin headers to
// the same interface layout so the versioned vtable offsets match exactly.
#undef QNN_API_VERSION_MINOR
#define QNN_API_VERSION_MINOR 29
#include "QNN/System/QnnSystemCommon.h"
// libQnnSystem bundled with the runtime reports system API 1.5.
#undef QNN_SYSTEM_API_VERSION_MINOR
#define QNN_SYSTEM_API_VERSION_MINOR 5

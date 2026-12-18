#pragma once
#include <cassert>
#include <sstream>
#include "QNN/QnnCommon.h"
// Runtime libs extracted from Local Dream are core API 2.29; pin headers to
// the same interface layout so the versioned vtable offsets match exactly.
#undef QNN_API_VERSION_MINOR
#define QNN_API_VERSION_MINOR 29

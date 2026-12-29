#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <utility>
#include <vector>

#ifdef TRANSFORMER_USE_DOUBLE
using Scalar = double;
#else
using Scalar = float;
#endif

// Select the numerical backend at compile time. The model uses the same API.
#ifdef TRANSFORMER_BACKEND_BASIC
inline constexpr bool optimizedBackend = false;
#include "backends/basic.hpp"
#else
inline constexpr bool optimizedBackend = true;
#include "backends/optimized.hpp"
#endif

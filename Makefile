CXX ?= c++
PROFILE ?= portable
PRECISION ?= float
TARGET = build/$(PROFILE)-$(PRECISION)/transformer_encoder
COMMON_FLAGS = -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -flto -fno-math-errno

ifeq ($(PROFILE),m1)
ARCH_FLAGS = -mcpu=apple-m1
else ifeq ($(PROFILE),pi1)
# Raspberry Pi 1 B+ / ARM1176, Raspberry Pi OS 32-bit (hard-float ABI).
ARCH_FLAGS = -mcpu=arm1176jzf-s -mfpu=vfp -mfloat-abi=hard
else ifneq ($(PROFILE),portable)
$(error PROFILE must be portable, m1 or pi1)
endif

ifeq ($(PRECISION),double)
PRECISION_FLAGS = -DTRANSFORMER_USE_DOUBLE
else ifneq ($(PRECISION),float)
$(error PRECISION must be float or double)
endif

.PHONY: all m1 pi1 test benchmark
all: $(TARGET)

$(TARGET): main.cpp transformer.h Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(PRECISION_FLAGS) $(CPPFLAGS) $(CXXFLAGS) main.cpp $(LDFLAGS) $(LDLIBS) -o $@

m1:
	$(MAKE) PROFILE=m1

pi1:
	$(MAKE) PROFILE=pi1

build/tests/numerics: tests/numerics.cpp transformer.h Makefile
	mkdir -p $(dir $@)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Wpedantic -DTRANSFORMER_USE_DOUBLE tests/numerics.cpp -o $@

test: $(TARGET) build/tests/numerics
	./build/tests/numerics
	python3 tests/smoke.py $(TARGET)

benchmark: $(TARGET)
	python3 tools/benchmark.py $(TARGET) $(BENCH_ARGS)

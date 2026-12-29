CXX ?= c++
BACKEND ?= basic
PROFILE ?= portable
PRECISION ?= float
BUILD_DIR = build/$(BACKEND)-$(PROFILE)-$(PRECISION)
TEST_DIR = build/$(BACKEND)-$(PROFILE)-double
HEADERS = $(wildcard include/*.hpp) include/backends/$(BACKEND).hpp
COMMON_FLAGS = -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -flto -fno-math-errno
TEST_FLAGS = -std=c++17 -O2 -Wall -Wextra -Wpedantic

ifeq ($(BACKEND),basic)
BACKEND_FLAGS = -DTRANSFORMER_BACKEND_BASIC
else ifneq ($(BACKEND),optimized)
$(error BACKEND must be basic or optimized)
endif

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

.PHONY: all m1 pi1 test test-all
all: $(BUILD_DIR)/transformer_demo $(BUILD_DIR)/training_demo

$(BUILD_DIR)/transformer_demo: demos/demo.cpp $(HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(BACKEND_FLAGS) $(PRECISION_FLAGS) -Iinclude $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/training_demo: demos/training_demo.cpp $(HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(BACKEND_FLAGS) $(PRECISION_FLAGS) -Iinclude $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(TEST_DIR)/numerics: tests/numerics.cpp $(HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) $(ARCH_FLAGS) $(BACKEND_FLAGS) -DTRANSFORMER_USE_DOUBLE -Iinclude $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

test: $(TEST_DIR)/numerics
	./$(TEST_DIR)/numerics

test-all:
	$(MAKE) BACKEND=basic test
	$(MAKE) BACKEND=optimized test

m1:
	$(MAKE) PROFILE=m1

pi1:
	$(MAKE) PROFILE=pi1

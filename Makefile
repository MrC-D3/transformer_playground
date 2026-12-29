CXX ?= c++
PROFILE ?= portable
PRECISION ?= float
BUILD_DIR = build/$(PROFILE)-$(PRECISION)
COMMON_FLAGS = -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wpedantic -flto -fno-math-errno
TEST_FLAGS = -std=c++17 -O2 -Wall -Wextra -Wpedantic
BASIC_HEADERS = basic/transformer.hpp basic/classification.hpp common/token_sequence.hpp
OPTIMIZED_HEADERS = optimized/transformer.hpp optimized/classification.hpp common/token_sequence.hpp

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

.PHONY: all m1 pi1 test
all: $(BUILD_DIR)/basic_demo $(BUILD_DIR)/training_demo $(BUILD_DIR)/optimized_demo

$(BUILD_DIR)/basic_demo: basic/demo.cpp $(BASIC_HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/training_demo: basic/training_demo.cpp $(BASIC_HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/optimized_demo: optimized/demo.cpp $(OPTIMIZED_HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(COMMON_FLAGS) $(ARCH_FLAGS) $(PRECISION_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/basic_numerics: basic/tests/numerics.cpp $(BASIC_HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) $(ARCH_FLAGS) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

$(BUILD_DIR)/optimized_numerics: optimized/tests/numerics.cpp $(OPTIMIZED_HEADERS) Makefile
	mkdir -p $(dir $@)
	$(CXX) $(TEST_FLAGS) $(ARCH_FLAGS) -DTRANSFORMER_USE_DOUBLE $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) $(LDLIBS) -o $@

test: $(BUILD_DIR)/basic_numerics $(BUILD_DIR)/optimized_numerics
	./$(BUILD_DIR)/basic_numerics
	./$(BUILD_DIR)/optimized_numerics

m1:
	$(MAKE) PROFILE=m1

pi1:
	$(MAKE) PROFILE=pi1

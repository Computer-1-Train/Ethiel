CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -Wall -Wextra -Wpedantic
OPENMP ?= 1
BLAS ?= 0
ifeq ($(OPENMP),1)
  EXTRA += -fopenmp
else
  EXTRA += -Wno-unknown-pragmas
endif
ifeq ($(BLAS),1)
  CPPFLAGS += -DETHIEL_BLAS
  LDLIBS += -lopenblas
endif
COMMON = src/model.cpp src/data.cpp src/training.cpp src/safetensors.cpp
HEADERS = $(wildcard src/*.hpp)
.PHONY: all test smoke clean
all: build/ethiel
build/ethiel: src/main.cpp $(COMMON) $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EXTRA) -Isrc src/main.cpp $(COMMON) $(LDLIBS) -o $@
build/tests: tests/tests.cpp $(COMMON) $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EXTRA) -Isrc tests/tests.cpp $(COMMON) $(LDLIBS) -o $@
test: build/tests build/ethiel
	OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 ./build/tests
	bash tests/smoke.sh
smoke: build/ethiel
	bash tests/smoke.sh
clean:
	rm -rf build
build/diagnose-sft: tests/diagnose-sft.cpp $(COMMON) $(HEADERS)
	mkdir -p build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(EXTRA) -Isrc tests/diagnose-sft.cpp $(COMMON) $(LDLIBS) -o $@

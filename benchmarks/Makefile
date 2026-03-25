# Makefile for HeFFTe r2c benchmark
#
# Usage:
#   make                     # build with default paths
#   make HEFFTE_DIR=/path     # custom HeFFTe install
#   make N=256               # run with different grid size
#   make run NP=4            # run with 4 MPI ranks

CC       = mpicc
CXX      = mpicxx
CFLAGS   = -O2 -Wall
CXXFLAGS = -O2 -Wall -std=c++14

# HeFFTe paths - adjust to your installation
HEFFTE_DIR ?= /usr/local
HEFFTE_INC  = -I$(HEFFTE_DIR)/include
HEFFTE_LIB  = -L$(HEFFTE_DIR)/lib -lheffte -Wl,-rpath,$(HEFFTE_DIR)/lib

# FFTW paths (HeFFTe backend)
FFTW_DIR ?= /usr/local
FFTW_INC  = -I$(FFTW_DIR)/include
FFTW_LIB  = -L$(FFTW_DIR)/lib -lfftw3 -lfftw3_mpi

# Combined
INCLUDES = $(HEFFTE_INC) $(FFTW_INC)
LIBS     = $(HEFFTE_LIB) $(FFTW_LIB) -lm -lstdc++

# Run parameters
NP ?= 4
N  ?= 512
NREPS ?= 3

TARGET = heffte_bench

OBJS = heffte_bench_main.o heffte_bench_fft.o

all: $(TARGET)

$(TARGET): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LIBS)

heffte_bench_main.o: heffte_bench_main.c heffte_bench.h
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

heffte_bench_fft.o: heffte_bench_fft.cpp heffte_bench.h
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

run: $(TARGET)
	mpirun -np $(NP) ./$(TARGET) $(N) $(NREPS)

clean:
	rm -f $(TARGET) $(OBJS)

.PHONY: all run clean

#! /usr/bin/bash

# 判断libtorch的c++ API
# python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"
export MPI_DIR=/home/public/soft/openmpi-4.1.7
export CUDA_DIR=/home/public/cuda-12.1
export TORCH_DIR=/home/public/soft/libtorch-cxx11-2.4.1-cu121

export CC=gcc
export CXX=g++
export NVCC=$CUDA_DIR/bin/nvcc
export MPICC=$MPI_DIR/bin/mpicc
export MPICXX=$MPI_DIR/bin/mpicxx

export CUDA_HOME=$CUDA_DIR
export TORCH_HOME=$TORCH_DIR
export CUDA_ARCH="70;80;86"
export TORCH_CUDA_ARCH_LIST="7.0 8.0 8.6"
export LAMMPS_CUDA_ARCH_LIST="sm_70;sm_80;sm_86"

TARGET_DIR=$(cd $(dirname $0); pwd)

# clean build dir
BUILD_DIR="build"
if [ ! -d "$BUILD_DIR" ]; then
    mkdir "$BUILD_DIR"
fi

cd $BUILD_DIR
cmake ../cmake \
    -D LAMMPS_SIZES=bigbig \
    -D DOWNLOAD_PACKAGES=off \
    -D PKG_FRAGPROTEIN=on \
    -D PKG_FRAGNUCLEIC=on \
    -D PKG_MANYBODY=yes \
    -D PKG_MOLECULE=on \
    -D PKG_RIGID=on \
    -D PKG_KSPACE=on \
    -D PKG_CHARTYPE=on \
    -D PKG_OPENMP=on \
    -D PKG_EXTRA-FIX=on \
    -D PKG_EXTRA-DUMP=on \
    -D PKG_EXTRA-MOLECULE=on \
	-D CMAKE_BUILD_TYPE=RelWithDebInfo \
    -D CMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1 -fsanitize=address -fno-omit-frame-pointer" \
    -D CMAKE_EXE_LINKER_FLAGS="-fsanitize=address" \
    -D CMAKE_SHARED_LINKER_FLAGS="-fsanitize=address" \
    -D CMAKE_PREFIX_PATH="$TORCH_HOME;$CUDA_HOME" \
    -D CMAKE_C_COMPILER=$CC \
    -D CMAKE_CXX_COMPILER=$CXX \
    -D CUDA_HOST_COMPILER=$CXX \
    -D CMAKE_CUDA_HOST_COMPILER=$CXX \
    -D CMAKE_CUDA_COMPILER=$NVCC \
    -D CMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -D CMAKE_CUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    -D CUDATOOLKIT_ROOT=$CUDA_HOME \
    -D TORCH_CUDA_ARCH_LIST="$TORCH_CUDA_ARCH_LIST" \
    -D MPI_C_COMPILER=$MPICC \
    -D MPI_CXX_COMPILER=$MPICXX \
    #-D CMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=1 -" \
    #-D PKG_GPU=on \
    #-D GPU_API=cuda \
    #-D GPU_ARCH=$LAMMPS_CUDA_ARCH_LIST \
    #-D CMAKE_BUILD_TYPE=Release \

make -j
export LD_LIBRARY_PATH=$TORCH_DIR/lib:$LD_LIBRARY_PATH

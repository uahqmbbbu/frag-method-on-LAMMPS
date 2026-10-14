#! /usr/bin/bash
#SBATCH -o lmp-1ubq-%j
#SBATCH -J lmp-1ubq
#SBATCH -p a100
#SBATCH -t 240:00:00
#SBATCH --mem=120G
#SBATCH -N 2
#SBATCH --ntasks-per-node=2
#SBATCH --ntasks-per-socket=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:2

# 激活环境，设定环境变量
#
module add compiler/cuda/12.1
module add mpi/openmpi/4.1.6
source /public/home/xiaohe/miniconda3/bin/activate openmm-torch
echo "Current workdir: $(pwd)"
echo "Python path: $(which python)"
echo "CUDA_VISIBLE_DEVICES：${CUDA_VISIBLE_DEVICES}"
export TORCH_DIR=$CONDA_PREFIX/lib/python3.10/site-packages/torch
export LD_LIBRARY_PATH=$TORCH_DIR/lib:$LD_LIBRARY_PATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# 三个环境变量影响性能表现
# FRAG_MAX_WEIGHT影响显卡最大任务并发，过大可能导致性能下降，过小会被自动提升到能完成FRAG_BATCH_SIZE个输入的数值
# FRAG_BATCH_SIZE影响单个模型一次计算多少个输入，影响显存以及使用
# OMP_NUM_THREADS影响LAMMPS本身的性能表现以及为模型准备输入的表现
export FRAG_MAX_WEIGHT=4000
export FRAG_BATCH_SIZE=128
export OMP_NUM_THREADS=12

# 根据输入文件里的推理方式决定np填几
# mpi的其他选项请根据自己集群的设定，此处为最慢的基础设定
# 支持-sf omp加速，不建议-sp gpu，因为可能会和模型互相抢占
mpirun -np 4 \
    -x LD_LIBRARY_PATH \
    --mca btl tcp,self \
    --mca pml ob1 \
    --mca btl_tcp_if_exclude lo,docker0,virbr0,stout0 \
    /public/home/xiaohe/jinfeng/jiabao/tmp/lmp-test/1ubq/lmp \
        -in input.lammps -sf omp


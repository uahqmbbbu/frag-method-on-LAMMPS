#! /usr/bin/bash

# need parmed
# 用lammps官方的和InterMol的分别转一遍，交叉获得正确的期望的文件，InterMol的提供正常的Atoms moleculeID
python ./tool/amber_to_lammps.py lmp-data.lammps lmp-parm.lammps ./amber/7ddn-equil.pdb -t ./amber/7ddn.parm7 -c 1 --charges 0 -b 0
python ./tool/convert.py --amb_in ./amber/7ddn.parm7 ./amber/4-equi.rst --lammps

# 更改 data.lammps
# 手动比较两者，对amber_to_lammps生成的作以下修改
# cell box 区域使用InterMol的cell box
# Atoms 区域在作对比无误后用InterlMOl的

# 更改 parm.lammps
# 改bond/angle/dihedral参数
# need atom range
python ./tool/modify_parm.py --data lmp-data.lammps --parm lmp-parm.lammps --range 1-48480

# 生成残基关系
./tool/pdb2residue amber/7ddn-min.pdb 7ddn-system.info

# 生成拓扑关系
python ./tool/extract_topo.py amber/7ddn.parm7 7ddn-topo.info --natoms 48480

# 故体系总粒子/残基/蛋白区 637479 99780 48480

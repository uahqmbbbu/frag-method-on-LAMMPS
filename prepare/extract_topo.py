import argparse
import sys
import os

import parmed as pmd

def generate_topo(prmtop_path, output_path, n_atoms=None):
    # 1. 加载拓扑文件
    print(f"[*] 正在加载拓扑文件: {prmtop_path}")
    try:
        parm = pmd.load_file(prmtop_path)
    except Exception as e:
        print(f"[!] 无法加载文件: {e}")
        return

    # 确定原子范围
    total_in_file = len(parm.atoms)
    max_id = n_atoms if n_atoms else total_in_file
    print(f"[*] 拓扑总原子数: {total_in_file}, 提取目标范围 (1 - {max_id})")

    # 2. 关系收集字典: (i, j) -> type (1:1-2, 2:1-3, 3:1-4)
    # i 始终小于 j
    relations = {}

    def add_relation(idx1, idx2, rel_type):
        i, j = sorted([idx1 + 1, idx2 + 1]) # 转换为 1-based 且 i < j
        # 范围检查
        if i > max_id or j > max_id:
            return
        # 最短路径原则：如果已经记录了更短的关系，则忽略当前长关系
        if (i, j) not in relations:
            relations[(i, j)] = rel_type

    # 3. 顺序提取 (核心：利用 set_relation 的覆盖逻辑实现优先级)
    print("[*] 正在分析 1-2 键 (Bonds)...")
    for bond in parm.bonds:
        add_relation(bond.atom1.idx, bond.atom2.idx, 1)

    print("[*] 正在分析 1-3 角 (Angles)...")
    for angle in parm.angles:
        add_relation(angle.atom1.idx, angle.atom3.idx, 2)

    print("[*] 正在分析 1-4 二面角 (Dihedrals)...")
    for dih in parm.dihedrals:
        if dih.improper:
            continue
        # 注意：这里会自动过滤掉 Improper 引起的 1-3 关系（如果已存在）
        add_relation(dih.atom1.idx, dih.atom4.idx, 3)

    # 4. 排序并写入文件 (为了 C++ 侧的行主序连续写入优化)
    print(f"[*] 正在排序并写入 {output_path}...")
    # 按照 i 升序，再按 j 升序排列
    sorted_pairs = sorted(relations.keys())

    with open(output_path, 'w') as f:
        # 写入简单的头信息，方便 C++ 校验
        f.write(f"# NATOMS {max_id}\n")
        f.write(f"# PAIRS {len(relations)}\n")
        for pair in sorted_pairs:
            f.write(f"{pair[0]} {pair[1]} {relations[pair]}\n")

    # 5. 统计信息
    counts = {1: 0, 2: 0, 3: 0}
    for r in relations.values():
        counts[r] += 1

    print("-" * 30)
    print(f"提取完成！统计结果:")
    print(f"  1-2 键 (Type 1): {counts[1]:>8d}")
    print(f"  1-3 角 (Type 2): {counts[2]:>8d}")
    print(f"  1-4 角 (Type 3): {counts[3]:>8d}")
    print(f"  总关系条数:      {len(relations):>8d}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 Amber 拓扑生成 LAMMPS 插件所需的先验拓扑关系文件")
    parser.add_argument("input", help="输入的 .prmtop 或 .parm7 文件")
    parser.add_argument("output", help="输出的文本文件名 (如 topo_config.txt)")
    parser.add_argument("--natoms", type=int, help="原胞内的前N个需要处理的原子")

    args = parser.parse_args()
    generate_topo(args.input, args.output, args.natoms)

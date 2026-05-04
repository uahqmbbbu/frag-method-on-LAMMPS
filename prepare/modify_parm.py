#!/usr/bin/env python3
"""
根据指定的原子序号，扫描 data.lammps 中的 Bonds/Angles/Dihedrals 记录，
将匹配到的类型对应的力常数（K）在 parm.lammps 中设置为零，并生成新文件 parm-mod.lammps。
用法：
    python modify_parm.py 28 29 30          # 指定多个原子序号
    python modify_parm.py --range 28-30     # 指定范围
    python modify_parm.py --data mydata.lammps --parm myparm.lammps 28 29 30
"""
import sys
import os
import argparse

def parse_atom_args(cli_args):
    """解析命令行参数中的原子序号，返回一个原子序号集合。
    参数可以是单个整数，或 --range start-end 的形式。
    """
    atoms = set()
    i = 0
    while i < len(cli_args):
        arg = cli_args[i]
        if arg == '--range':
            if i + 1 >= len(cli_args):
                raise ValueError("--range 需要参数 start-end")
            range_str = cli_args[i + 1]
            try:
                start, end = map(int, range_str.split('-'))
                atoms.update(range(start, end + 1))
            except ValueError:
                raise ValueError("范围格式应为 start-end")
            i += 2
        else:
            try:
                atoms.add(int(arg))
            except ValueError:
                raise ValueError(f"无效的原子序号：{arg}")
            i += 1
    return atoms

def find_section(lines, section_name):
    """找到以 section_name 开头的行号（忽略大小写和前后空格）。"""
    for idx, line in enumerate(lines):
        if line.strip() == section_name:
            return idx
    return -1

def collect_types_from_data(data_path, atom_set):
    """扫描 data.lammps，返回三个集合：bond_types, angle_types, dihedral_types"""
    with open(data_path, 'r') as f:
        lines = f.readlines()

    # 找到各个部分的位置
    bond_start = find_section(lines, 'Bonds')
    angle_start = find_section(lines, 'Angles')
    dihedral_start = find_section(lines, 'Dihedrals')

    if bond_start == -1 or angle_start == -1 or dihedral_start == -1:
        raise RuntimeError("data.lammps 中缺少必要的部分")

    bond_types = set()
    angle_types = set()
    dihedral_types = set()

    # 扫描 Bonds（从 bond_start+2 开始，跳过标题行和空行）
    i = bond_start + 2
    while i < len(lines) and lines[i].strip() != '' and not lines[i].startswith('Angles'):
        parts = lines[i].split()
        if len(parts) >= 4:
            idx_type = int(parts[1])
            atom1 = int(parts[2])
            atom2 = int(parts[3])
            if atom1 in atom_set or atom2 in atom_set:
                bond_types.add(idx_type)
        i += 1

    # 扫描 Angles
    i = angle_start + 2
    while i < len(lines) and lines[i].strip() != '' and not lines[i].startswith('Dihedrals'):
        parts = lines[i].split()
        if len(parts) >= 5:
            idx_type = int(parts[1])
            atom1 = int(parts[2])
            atom2 = int(parts[3])
            atom3 = int(parts[4])
            if atom1 in atom_set or atom2 in atom_set or atom3 in atom_set:
                angle_types.add(idx_type)
        i += 1

    # 扫描 Dihedrals
    i = dihedral_start + 2
    while i < len(lines) and lines[i].strip() != '':
        parts = lines[i].split()
        if len(parts) >= 6:
            idx_type = int(parts[1])
            atom1 = int(parts[2])
            atom2 = int(parts[3])
            atom3 = int(parts[4])
            atom4 = int(parts[5])
            if (atom1 in atom_set or atom2 in atom_set or
                atom3 in atom_set or atom4 in atom_set):
                dihedral_types.add(idx_type)
        i += 1

    return bond_types, angle_types, dihedral_types

def modify_parm(parm_path, bond_types, angle_types, dihedral_types, output_path):
    """读取 parm.lammps，修改匹配类型的力常数为零，写入新文件"""
    with open(parm_path, 'r') as f:
        lines = f.readlines()

    new_lines = []
    for line in lines:
        stripped = line.strip()
        # 保留注释行和空行
        if stripped.startswith('#') or stripped == '':
            new_lines.append(line)
            continue

        parts = stripped.split()
        if len(parts) < 2:
            new_lines.append(line)
            continue

        if parts[0] == 'bond_coeff':
            try:
                coeff_type = int(parts[1])
            except ValueError:
                new_lines.append(line)
                continue
            if coeff_type in bond_types:
                # 格式：bond_coeff type K r0
                words = line.split()
                if len(words) >= 3:
                    words[2] = '0.0000'
                    new_line = ' '.join(words) + '\n'
                    new_lines.append(new_line)
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        elif parts[0] == 'angle_coeff':
            try:
                coeff_type = int(parts[1])
            except ValueError:
                new_lines.append(line)
                continue
            if coeff_type in angle_types:
                words = line.split()
                if len(words) >= 3:
                    words[2] = '0.0000'
                    new_line = ' '.join(words) + '\n'
                    new_lines.append(new_line)
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        elif parts[0] == 'dihedral_coeff':
            try:
                coeff_type = int(parts[1])
            except ValueError:
                new_lines.append(line)
                continue
            if coeff_type in dihedral_types:
                # 格式：dihedral_coeff type m K1 n1 d1 K2 n2 d2 ...
                words = line.split()
                if len(words) >= 3:
                    m = int(words[2])
                    pos = 3  # 第一个 Ki 的位置
                    for _ in range(m):
                        if pos + 2 < len(words):
                            words[pos] = '0.0000'  # Ki
                            pos += 3  # 跳过 ni 和 di
                    new_line = ' '.join(words) + '\n'
                    new_lines.append(new_line)
                else:
                    new_lines.append(line)
            else:
                new_lines.append(line)

        else:
            new_lines.append(line)

    with open(output_path, 'w') as f:
        f.writelines(new_lines)

def main():
    parser = argparse.ArgumentParser(
        description='根据原子序号修改LAMMPS力场参数文件中的力常数',
        epilog='示例：\n'
               '  python %(prog)s 28 29 30\n'
               '  python %(prog)s --range 28-30\n'
               '  python %(prog)s --data mydata.lammps --parm myparm.lammps 28 29 30',
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('atoms', nargs='*', type=int, help='原子序号列表（例如 28 29 30）')
    parser.add_argument('--range', metavar='start-end', help='原子序号范围，例如 28-30')
    parser.add_argument('--data', default='lmp-data.lammps', help='data.lammps 文件路径（默认：lmp-data.lammps）')
    parser.add_argument('--parm', default='lmp-parm.lammps', help='parm.lammps 文件路径（默认：lmp-parm.lammps）')
    args = parser.parse_args()

    # 构建原子序号集合
    atom_set = set(args.atoms)
    if args.range:
        try:
            start, end = map(int, args.range.split('-'))
            atom_set.update(range(start, end + 1))
        except ValueError:
            print("错误：范围格式应为 start-end")
            sys.exit(1)

    if not atom_set:
        print("错误：未指定原子序号。请提供原子序号列表或使用 --range。")
        parser.print_help()
        sys.exit(1)

    print(f"指定的原子序号：{sorted(atom_set)}")

    data_file = args.data
    parm_file = args.parm

    # 生成输出文件名：在 parm 文件名的基础部分后添加 -mod，扩展名不变
    parm_dir, parm_base = os.path.split(parm_file)
    parm_name, parm_ext = os.path.splitext(parm_base)
    if parm_ext == '':
        parm_ext = '.lammps'
    output_base = f"{parm_name}-mod{parm_ext}"
    output_file = os.path.join(parm_dir, output_base) if parm_dir else output_base

    print(f"使用 data 文件：{data_file}")
    print(f"使用 parm 文件：{parm_file}")
    print(f"输出文件：{output_file}")

    try:
        bond_types, angle_types, dihedral_types = collect_types_from_data(data_file, atom_set)
        print(f"找到的 bond types: {sorted(bond_types)}")
        print(f"找到的 angle types: {sorted(angle_types)}")
        print(f"找到的 dihedral types: {sorted(dihedral_types)}")

        modify_parm(parm_file, bond_types, angle_types, dihedral_types, output_file)
        print(f"修改后的参数文件已保存为：{output_file}")

    except Exception as e:
        print(f"处理出错：{e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()

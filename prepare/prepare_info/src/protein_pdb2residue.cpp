#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "meika/pdb.h"
#include "meika/system.h"
#include "protein_residue_info.h"

int main(int argc, char *argv[]) {
    if (argc != 4) {
        std::cout << "Usage: " << argv[0]
                  << " <pdb_file> <output_file> <residue_atom_range>\n";
        return 1;
    }

    std::string pdb_file = argv[1];
    std::string output_file = argv[2];
    int max_atom = std::atoi(argv[3]);

    // 1. 读取 PDB
    meika::system::System sys;
    try {
        sys = meika::pdb::readPDB(pdb_file);
    } catch (const std::exception &e) {
        std::cerr << "Failed to read PDB file: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "Read " << sys.n << " atoms from PDB.\n";

    // 2. 按残基分组
    std::map<int, std::vector<int>> residue_atoms; // 存储原子索引
    for (int i = 0; i < max_atom; ++i) {
        int res_idx = sys.res_idx[i];
        residue_atoms[res_idx].push_back(i);
    }
    std::cout << "Found " << residue_atoms.size() << " unique residues.\n";

    // 3. 交互式输入链信息
    int n_chains;
    std::cout << "How many chains? ";
    std::cin >> n_chains;
    if (std::cin.fail() || n_chains <= 0) {
        std::cerr << "Invalid number of chains.\n";
        return 1;
    }
    struct ChainRange {
        int start_res;
        int end_res;
    };
    std::vector<ChainRange> chains;
    // 清除换行符
    std::cin.ignore(1000, '\n');
    for (int i = 0; i < n_chains; ++i) {
        ChainRange cr;
        std::cout << "Chain " << i + 1 << ":\n";
        std::cout << "  Begin residue number (1‑based): ";
        std::cin >> cr.start_res;
        std::cout << "  End   residue number (1‑based): ";
        std::cin >> cr.end_res;
        // 清除换行符以便下一次读取
        std::cin.ignore(1000, '\n');
        chains.push_back(cr);
    }

    // 4. 为每个残基构建 ResidueInfo
    std::vector<ResidueInfo> residues;
    for (const auto &entry : residue_atoms) {
        int res_num = entry.first;
        const std::vector<int> &atom_indices = entry.second;

        // 确定氨基酸类型
        std::string res_name =
            sys.res_name[atom_indices[0]]; // 取第一个原子的残基名称
        // 跳过水分子（WAT/HOH）
        if (res_name == "WAT" || res_name == "HOH") { continue; }
        Amino amino = residue_name_to_amino(res_name);
        if (amino == Amino::COUNT) {
            std::cerr << "Warning: unknown residue " << res_name
                      << " at residue " << res_num << ". Skipping.\n";
            continue;
        }
        int amino_type = static_cast<int>(amino);

        // 判断链起止
        bool is_chain_begin = false;
        bool is_chain_end = false;
        for (const auto &cr : chains) {
            if (cr.start_res == res_num) { is_chain_begin = true; }
            if (cr.end_res == res_num) { is_chain_end = true; }
        }

        // 根据残基类型确定需要查找的原子
        bool has_H = true;
        bool has_HA = true;
        if (res_name == "PRO") { has_H = false; }
        if (res_name == "GLY") { has_HA = false; }

        // 统计原子数
        int count = atom_indices.size();

        // 查找骨架原子索引（1‑based 原子序号）
        int n_idx = -1, ca_idx = -1, c_idx = -1, o_idx = -1;
        // 连接子相关原子索引
        int linker_n = -1;
        int linker_ca1 = -1;
        int linker_ca2 = -1;

        for (int idx : atom_indices) {
            std::string atom_name = sys.name[idx];
            // 去除空格（PDB 原子名称可能带有前导/后缀空格）
            atom_name.erase(
                std::remove(atom_name.begin(), atom_name.end(), ' '),
                atom_name.end());

            if (atom_name == "N") {
                n_idx = idx + 1; // 转换为 1‑based
            } else if (atom_name == "CA") {
                ca_idx = idx + 1;
            } else if (atom_name == "C") {
                c_idx = idx + 1;
            } else if (atom_name == "O") {
                o_idx = idx + 1;
            } else if (has_H && atom_name == "H") {
                linker_n = idx + 1;
            } else if (!has_H && atom_name == "CD") {
                linker_n = idx + 1;
            } else if (has_HA && atom_name == "HA") {
                linker_ca1 = idx + 1;
            } else if (has_HA && atom_name == "CB") {
                linker_ca2 = idx + 1;
            } else if (!has_HA && atom_name == "HA2") {
                linker_ca1 = idx + 1;
            } else if (!has_HA && atom_name == "HA3") {
                linker_ca2 = idx + 1;
            }
        }

        residues.push_back({amino_type, is_chain_begin, is_chain_end, has_H,
                            has_HA, count, ca_idx, n_idx, c_idx, o_idx,
                            linker_n, linker_ca1, linker_ca2});
    }

    // 5. 输出到文件
    std::ofstream outfile(output_file);
    if (!outfile) {
        std::cerr << "Failed to open output file: " << output_file << std::endl;
        return 1;
    }
    for (const auto &res : residues) {
        outfile << std::setw(2) << res.amino_type << ' ' << std::setw(1)
                << res.is_chain_begin << ' ' << std::setw(1) << res.is_chain_end
                << ' ' << std::setw(1) << res.has_H << ' ' << std::setw(1)
                << res.has_HA << ' ' << std::setw(2) << res.count << ' '
                << std::setw(5) << res.ca_idx << ' ' << std::setw(5)
                << res.n_idx << ' ' << std::setw(5) << res.c_idx << ' '
                << std::setw(5) << res.o_idx << ' ' << std::setw(5)
                << res.linker_n << ' ' << std::setw(5) << res.linker_ca1 << ' '
                << std::setw(5) << res.linker_ca2 << '\n';
    }
    outfile.close();

    return 0;
}

#pragma once
#ifndef RESIDUE_INFO_H
#define RESIDUE_INFO_H

#include <array>
#include <string>
#include <unordered_map>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <vector>

// 维护所有的氨基酸名称
#define AMINO_LIST(V)                                                          \
    V(ACE_NME)                                                                 \
    V(ALA)                                                                     \
    V(ARG)                                                                     \
    V(ASN)                                                                     \
    V(ASP)                                                                     \
    V(CYS)                                                                     \
    V(GLN)                                                                     \
    V(GLU)                                                                     \
    V(GLY)                                                                     \
    V(HIS)                                                                     \
    V(ILE)                                                                     \
    V(LEU)                                                                     \
    V(LYS)                                                                     \
    V(MET)                                                                     \
    V(PHE)                                                                     \
    V(PRO)                                                                     \
    V(SER)                                                                     \
    V(THR)                                                                     \
    V(TRP)                                                                     \
    V(TYR)                                                                     \
    V(VAL)

// 自动生成枚举类
enum class Amino : int {
#define AS_ENUM(name) name,
    AMINO_LIST(AS_ENUM)
#undef AS_ENUM
        COUNT // 自动获取总数
};

// 自动生成字符串名称列表
const std::array<std::string, static_cast<std::size_t>(Amino::COUNT)>
    AMINONAMES = {
#define AS_STRING(name) #name,
        AMINO_LIST(AS_STRING)
#undef AS_STRING
};

// 从字符串名称到枚举值的映射
inline std::unordered_map<std::string, Amino> create_amino_map() {
    std::unordered_map<std::string, Amino> map;
    for (std::size_t i = 0; i < static_cast<std::size_t>(Amino::COUNT); ++i) {
        map[AMINONAMES[i]] = static_cast<Amino>(i);
    }
    return map;
}

// 获取全局映射
inline const std::unordered_map<std::string, Amino> &get_amino_map() {
    static const std::unordered_map<std::string, Amino> amino_map =
        create_amino_map();
    return amino_map;
}

// 将三字母残基名称转换为 Amino 枚举，若未知则返回 Amino::COUNT
inline Amino residue_name_to_amino(const std::string &res_name) {
    // 特殊处理 ACE 和 NME
    if (res_name == "ACE" || res_name == "NME") { return Amino::ACE_NME; }
    const auto &map = get_amino_map();
    auto it = map.find(res_name);
    if (it != map.end()) { return it->second; }
    return Amino::COUNT; // 表示未知
}

struct ResidueInfo {
    int amino_type;
    bool is_chain_begin, is_chain_end;
    bool has_H, has_HA;
    int count;
    int ca_idx, n_idx, c_idx, o_idx;
    int linker_n, linker_ca1, linker_ca2;
};

// 示例用法：
//   std::vector<ResidueInfo> residues = read_residue_info("output.txt");
//   for (const auto& res : residues) {
//       std::cout << res.amino_type << " " << res.ca_idx << ... << std::endl;
//   }
//
// 从输入流中读取 ResidueInfo 列表
inline std::vector<ResidueInfo> read_residue_info(std::istream &is) {
    std::vector<ResidueInfo> residues;
    std::string line;
    while (std::getline(is, line)) {
        if (line.empty() || line[0] == '#') continue; // 跳过注释行
        std::istringstream iss(line);
        ResidueInfo res;
        if (!(iss >> res.amino_type >> res.is_chain_begin >> res.is_chain_end >>
              res.has_H >> res.has_HA >> res.count >> res.ca_idx >> res.n_idx >>
              res.c_idx >> res.o_idx >> res.linker_n >> res.linker_ca1 >>
              res.linker_ca2)) {
            throw std::runtime_error("Invalid line format: " + line);
        }
        residues.push_back(res);
    }
    return residues;
}

// 从文件中读取 ResidueInfo 列表
inline std::vector<ResidueInfo> read_residue_info(const std::string &filename) {
    std::ifstream infile(filename);
    if (!infile) { throw std::runtime_error("Cannot open file: " + filename); }
    return read_residue_info(infile);
}

#endif // RESIDUE_INFO_H

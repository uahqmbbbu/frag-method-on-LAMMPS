#pragma once
#ifndef TOPO_MATRIX_H
#define TOPO_MATRIX_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

/**
 * 压缩的 2‑bit 拓扑矩阵，用于存储原子对之间的特殊关系（1‑2、1‑3、1‑4）。
 *
 * 存储方案：
 *   - 只存储严格上三角部分 (i < j)
 *   - 每个关系用 2 bits 编码：0 (无关系), 1 (1‑2), 2 (1‑3), 3 (1‑4)
 *   - 内存占用 ≈ N(N‑1)/2 * 2 bits ≈ N(N‑1)/4 字节
 *
 * 示例：
 *   TopoMatrix matrix(30000);
 *   matrix.load_from_text("topo_config.txt");
 *   uint8_t rel = matrix.get_relation(42, 67);
 *   // rel ∈ {0,1,2,3}
 */
class TopoMatrix {
  public:
    // 关系类型枚举（与 Python 脚本输出一致）
    enum RelType : uint8_t {
        REL_NONE = 0, // 无特殊关系
        REL_12 = 1,   // 1‑2 键
        REL_13 = 2,   // 1‑3 角
        REL_14 = 3    // 1‑4 二面角
    };

    explicit TopoMatrix(std::size_t num_atoms) : num_atoms_(num_atoms) {
        if (num_atoms_ == 0) {
            throw std::invalid_argument(
                "TopoMatrix: num_atoms must be positive");
        }

        // 1. 安全计算总对数，防止乘法溢出
        // 先转为 64 位，且处理 N=1 的情况
        total_pairs_ =
            (num_atoms_ < 2)
                ? 0
                : (static_cast<uint64_t>(num_atoms_) * (num_atoms_ - 1) / 2);

        // 分配位数组，每个字节存储 4 个对
        std::size_t data_size = (total_pairs_ + 3) / 4;
        data_.resize(data_size, 0); // 初始化为全 0 (REL_NONE)

        // 预计算行偏移表 row_offsets[i] = i*N - i*(i+1)/2
        row_offsets_.resize(num_atoms_);
        for (std::size_t i = 0; i < num_atoms_; ++i) {
            uint64_t i64 = i;
            uint64_t n64 = num_atoms_;
            row_offsets_[i] =
                static_cast<std::size_t>(i64 * n64 - i64 * (i64 + 1) / 2);
        }
    }

    void load_from_text(const std::string &filename) {
        std::ifstream infile(filename);
        if (!infile) {
            throw std::runtime_error("TopoMatrix: cannot open file " +
                                     filename);
        }

        std::size_t line_num = 0;
        std::string line;
        while (std::getline(infile, line)) {
            ++line_num;
            if (line.empty() || line[0] == '#') continue;

            std::istringstream iss(line);
            std::size_t i, j;
            int rel_int;
            if (!(iss >> i >> j >> rel_int)) {
                std::cerr << "Warning: malformed line " << line_num << " in "
                          << filename << " ignored\n";
                continue;
            }
            // 转换为 0‑based 索引
            --i;
            --j;
            if (i == j) {
                std::cerr << "Warning: atom index equil at line " << line_num
                          << "!.\n";
                continue;
            }
            if (i >= num_atoms_ || j >= num_atoms_) {
                std::cerr << "Warning: atom index out of range at line "
                          << line_num << " (max " << num_atoms_
                          << ") ignored\n";
                continue;
            }
            if (rel_int < 1 || rel_int > 3) {
                std::cerr << "Warning: invalid relation value " << rel_int
                          << " at line " << line_num << " ignored\n";
                continue;
            }
            uint8_t rel = static_cast<uint8_t>(rel_int);
            // 存储关系（set_bits 会自动处理 i>j 的情况）
            if (i > j) std::swap(i, j);
            std::size_t idx = pair_index(i, j);
            set_bits(idx, rel);
        }
        std::cout << "TopoMatrix: loaded " << line_num << " lines from "
                  << filename << "\n";
    }

    // 传0-based
    uint8_t get_relation(std::size_t i, std::size_t j) const {
        if (i == j) return REL_NONE;
        if (i > j) std::swap(i, j);
        std::size_t idx = pair_index(i, j);
        return get_bits(idx);
    }

    std::size_t num_atoms() const { return num_atoms_; }
    std::size_t total_pairs() const { return total_pairs_; }

  private:
    std::size_t num_atoms_;
    std::size_t total_pairs_; // N(N‑1)/2
    std::vector<uint8_t> data_; // 2‑bit 压缩数组，大小为 ceil(total_pairs_ / 4)
    std::vector<std::size_t> row_offsets_; // 预计算的行偏移，加速索引

    // 调用者保证 i < j
    std::size_t pair_index(std::size_t i, std::size_t j) const {
        return row_offsets_[i] + (j - i - 1);
    }

    // 位操作辅助函数
    void set_bits(std::size_t idx, uint8_t value) {
        std::size_t byte_idx = idx >> 2;     // idx / 4
        int shift = (idx & 0x3) << 1;        // (idx % 4) * 2
        data_[byte_idx] &= ~(0x03 << shift); // 清零
        data_[byte_idx] |= (value & 0x03) << shift;
    }

    uint8_t get_bits(std::size_t idx) const {
        std::size_t byte_idx = idx >> 2;
        int shift = (idx & 0x3) << 1;
        return (data_[byte_idx] >> shift) & 0x03;
    }
};

#endif // TOPO_MATRIX_H

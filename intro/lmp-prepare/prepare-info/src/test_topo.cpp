#include "topo_matrix.h"

#include <vector>

#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

int main(int argc, char *argv[]) {
    if (argc != 3) {
        std::cerr << "用法: " << argv[0] << " <文本关系文件> <原子总数>\n";
        std::cerr << "示例: " << argv[0] << " ../topo_config.txt 14998\n";
        return 1;
    }
    std::string text_file = argv[1];
    std::size_t num_atoms = std::stoul(argv[2]);

    std::cout << "=== 验证 TopoMatrix ===\n";
    std::cout << "原子总数: " << num_atoms << "\n";
    std::cout << "文本文件: " << text_file << "\n";

    // 1. 读取文本文件，存储期望的关系
    struct RelationRecord {
        std::size_t i, j;
        uint8_t type;
    };
    std::vector<RelationRecord> expected;

    std::ifstream infile(text_file);
    if (!infile) {
        std::cerr << "错误：无法打开文件 " << text_file << "\n";
        return 1;
    }

    std::string line;
    std::size_t line_count = 0;
    while (std::getline(infile, line)) {
        ++line_count;
        if (line.empty() || line[0] == '#') continue;

        std::istringstream iss(line);
        std::size_t raw_i, raw_j;
        int rel_int;
        if (!(iss >> raw_i >> raw_j >> rel_int)) {
            std::cerr << "[?] 警告: 第 " << line_count << " 行格式错误，跳过\n";
            continue;
        }

        std::size_t i = raw_i - 1;
        std::size_t j = raw_j - 1;
        if (i >= num_atoms || j >= num_atoms) {
            std::cerr << "警告：第 " << line_count
                      << " 行原子索引超出范围，已跳过\n";
            continue;
        }
        if (i == j) {
            std::cerr << "警告：第 " << line_count
                      << " 行原子索引相同，已跳过\n";
            continue;
        }

        if (i > j) std::swap(i, j);
        uint8_t rel = static_cast<uint8_t>(rel_int);
        expected.push_back({i, j, rel});
    }
    std::cout << "读取 " << expected.size() << " 条预期关系\n";

    // 2. 构建矩阵并加载文本文件
    TopoMatrix matrix(num_atoms);
    try {
        matrix.load_from_text(text_file);
    } catch (const std::exception &e) {
        std::cerr << "加载失败: " << e.what() << "\n";
        return 1;
    }
    std::cout << "矩阵加载完成\n";

    // 3. 验证每条预期关系是否匹配
    bool pass_test = true;
    std::size_t mismatch = 0;

    for (const auto &rec : expected) {
        uint8_t got_ij = matrix.get_relation(rec.i, rec.j);
        uint8_t got_ji = matrix.get_relation(rec.j, rec.i);

        if (got_ij != rec.type or got_ji != rec.type) {
            pass_test = false;
            if (mismatch < 10) {
                std::cerr << "    [X] 不匹配! 原子对 (" << rec.i + 1 << ", "
                          << rec.j + 1 << ")\n"
                          << "        预期: " << (int)rec.type
                          << " | 矩阵(i,j): " << (int)got_ij
                          << " | 矩阵(j,i): " << (int)got_ji << "\n";
            }
            mismatch++;
        }
    }

    if (pass_test) {
        std::cout << "    [V] 正向关系与对称性验证全部通过。\n";
    } else {
        std::cerr << "    [X] 失败: 共有 " << mismatch << " 处不匹配。\n";
        return 1;
    }

    // 4. 抽样检查未列出的关系应为 REL_NONE
    // 随机选取 1000 对原子，确保它们不在 expected 中时矩阵返回 REL_NONE
    std::cout << "[*] 正在执行随机抽样（空值验证与自相关验证）...\n";

    // 为了二分查找，先对预期关系排序
    std::sort(expected.begin(), expected.end(),
              [](const RelationRecord &a, const RelationRecord &b) {
                  if (a.i != b.i) return a.i < b.i;
                  return a.j < b.j;
              });

    std::srand(12345); // 固定种子
    std::size_t none_errors = 0;
    const int sample_count = 5000;

    for (int s = 0; s < sample_count; ++s) {
        std::size_t i = std::rand() % num_atoms;
        std::size_t j = std::rand() % num_atoms;

        // 检查 i == j (自相关)
        if (i == j) {
            uint8_t got = matrix.get_relation(i, j);
            if (got != 0) {
                if (none_errors < 5)
                    std::cerr << "    [X] 自相关错误: 原子 " << i + 1
                              << " 与自身关系预期 0，实际得到 "
                              << static_cast<int>(got) << "\n";
                none_errors++;
            }
            continue;
        }

        // 检查该对是否在预期列表中
        size_t ti = i, tj = j;
        if (ti > tj) std::swap(ti, tj);

        auto it = std::lower_bound(
            expected.begin(), expected.end(), RelationRecord{ti, tj, 0},
            [](const RelationRecord &a, const RelationRecord &b) {
                if (a.i != b.i) return a.i < b.i;
                return a.j < b.j;
            });

        bool is_defined = (it != expected.end() && it->i == ti && it->j == tj);

        if (!is_defined) {
            uint8_t got = matrix.get_relation(i, j);
            if (got != 0) {
                if (none_errors < 5) {
                    std::cerr << "    [X] 意外值: 未定义的对 (" << i + 1 << ","
                              << j + 1 << ") 返回了 " << (int)got << "\n";
                }
                none_errors++;
            }
        }
    }

    if (none_errors == 0) {
        std::cout << "    [V] " << sample_count << " 次随机抽样验证通过。\n";
    } else {
        std::cerr << "    [X] 失败: 抽样中发现 " << none_errors
                  << " 处异常值。\n";
        return 1;
    }

    // 5. 内存与效率统计
    std::size_t total_pairs = num_atoms * (num_atoms - 1) / 2;
    std::size_t bytes = (total_pairs + 3) / 4; // 2-bit 布局
    std::cout << "[*] 统计信息:\n";
    std::cout << "    - 总对数 (N*(N-1)/2): " << total_pairs << "\n";
    std::cout << "    - 矩阵内存占用: " << std::fixed << std::setprecision(2)
              << bytes / 1024.0 / 1024.0 << " MB\n";
    std::cout << "========================================\n";
    std::cout << "   所有验证项已通过！矩阵可安全投产。\n";
    std::cout << "========================================\n";

    return 0;
}

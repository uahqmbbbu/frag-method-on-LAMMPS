#include "protein_residue_info.h"
#include <iostream>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <input_file>\n";
        return 1;
    }
    try {
        std::vector<ResidueInfo> residues = read_residue_info(argv[1]);
        std::cout << "Successfully read " << residues.size() << " residues.\n";
        // 打印前三个残基的信息
        for (size_t i = 0; i < residues.size(); ++i) {
            const auto &res = residues[i];
            std::cout << "Residue " << i << ": amino_type=" << res.amino_type
                      << " count=" << res.count << " ca_idx=" << res.ca_idx
                      << " linker_n=" << res.linker_n << "\n";
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}

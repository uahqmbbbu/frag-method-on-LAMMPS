#pragma once
#ifndef LMP_FIX_FRAGMLP_NUCLEIC_STRUCT
#define LMP_FIX_FRAGMLP_NUCLEIC_STRUCT

#include "lmptype.h"

#include <algorithm>
#include <vector>

namespace FixFragNucleicStruc {
constexpr double CHLength = 1.09;
constexpr double NHLength = 1.01;
constexpr double OHLength = 0.96;

constexpr int MODEL_TYPE_H = 1;
constexpr int MODEL_TYPE_C = 6;
constexpr int MODEL_TYPE_N = 7;
constexpr int MODEL_TYPE_O = 8;
constexpr int MODEL_TYPE_P = 15;
constexpr int MODEL_TYPE_S = 16;
constexpr int MODEL_TYPE_UNKNOWN = -1;
}    // namespace FixFragNucleicStruc

constexpr int MAX_NUCLEIC_RES_ATOMS = 50;

struct alignas(64) LocalNucleicInfo {
  bool is_chain_begin = false;
  bool is_chain_end = false;
  int count = 0;
  int c5_idx = -1;
  int c3c_idx = -1;
  int op3_idx = -1;
  int atoms[MAX_NUCLEIC_RES_ATOMS];
  LAMMPS_NS::tagint atom_tags[MAX_NUCLEIC_RES_ATOMS];

  LocalNucleicInfo()
  {
    std::fill(atoms, atoms + MAX_NUCLEIC_RES_ATOMS, -1);
    std::fill(atom_tags, atom_tags + MAX_NUCLEIC_RES_ATOMS, 0);
  }
};

struct NucleicInfo {
  bool is_chain_begin, is_chain_end;
  int count;
  int c5_idx, c3c_idx, op3_idx;
};

struct MACEInput {
  int n = 0;
  std::vector<int> species;
  std::vector<double> positions;
};

#endif

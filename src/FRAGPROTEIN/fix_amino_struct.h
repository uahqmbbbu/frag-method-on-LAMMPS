#pragma once
#ifndef LMP_FIX_FRAGMLP_AMINO_STRUCT
#define LMP_FIX_FRAGMLP_AMINO_STRUCT

#include "lmptype.h"

#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace FixFragProteinStruc {
constexpr double CHLength = 1.09;
constexpr double NHLength = 1.01;
constexpr double OHLength = 0.96;

constexpr int MODEL_TYPE_H = 0;
constexpr int MODEL_TYPE_C = 1;
constexpr int MODEL_TYPE_N = 2;
constexpr int MODEL_TYPE_O = 3;
constexpr int MODEL_TYPE_S = 4;
constexpr int MODEL_TYPE_UNKNOWN = -1;
}    // namespace FixFragProteinStruc

// 维护所有的氨基酸名称
#define AMINO_LIST(V) \
  V(ACE_NME)          \
  V(ALA)              \
  V(ARG)              \
  V(ASN)              \
  V(ASP)              \
  V(CYS)              \
  V(GLN)              \
  V(GLU)              \
  V(GLY)              \
  V(HIS)              \
  V(ILE)              \
  V(LEU)              \
  V(LYS)              \
  V(MET)              \
  V(PHE)              \
  V(PRO)              \
  V(SER)              \
  V(THR)              \
  V(TRP)              \
  V(TYR)              \
  V(VAL)

// 自动生成枚举类
enum class Amino : int {
#define AS_ENUM(name) name,
  AMINO_LIST(AS_ENUM)
#undef AS_ENUM
      COUNT    // 自动获取总数
};

// 自动生成字符串名称列表
const std::array<std::string, static_cast<size_t>(Amino::COUNT)> AMINONAMES = {
#define AS_STRING(name) #name,
    AMINO_LIST(AS_STRING)
#undef AS_STRING
};

// 每种氨基酸类型的固定原子数（假数据，需用户替换）
const std::array<int, static_cast<std::size_t>(Amino::COUNT)> FIXED_ATOM_COUNTS = {
    12,    // ACE_NME
    22,    // ALA
    36,    // ARG
    26,    // ASN
    24,    // ASP
    23,    // CYS
    29,    // GLN
    27,    // GLU
    19,    // GLY
    29,    // HIS
    31,    // ILE
    31,    // LEU
    34,    // LYS
    29,    // MET
    32,    // PHE
    26,    // PRO
    23,    // SER
    26,    // THR
    36,    // TRP
    33,    // TYR
    28,    // VAL
};

const int MAX_TYPE_ATOM = *std::max_element(FIXED_ATOM_COUNTS.begin(), FIXED_ATOM_COUNTS.end());

constexpr int MAX_PROTEIN_RES_ATOMS = 40;

struct alignas(64) LocalAminoInfo {
  int amino_type = 0;
  bool is_chain_begin = false;
  bool is_chain_end = false;
  bool has_H = false;
  bool has_HA = false;
  int count = 0;
  int ca_idx = -1;
  int n_idx = -1;
  int c_idx = -1;
  int o_idx = -1;
  int linker_n = -1;
  int linker_ca1 = -1;
  int linker_ca2 = -1;
  int atoms[MAX_PROTEIN_RES_ATOMS];
  LAMMPS_NS::tagint atom_tags[MAX_PROTEIN_RES_ATOMS];

  LocalAminoInfo()
  {
    std::fill(atoms, atoms + MAX_PROTEIN_RES_ATOMS, -1);
    std::fill(atom_tags, atom_tags + MAX_PROTEIN_RES_ATOMS, 0);
  }
};

struct AminoInfo {
  int amino_type;
  bool is_chain_begin, is_chain_end;
  bool has_H, has_HA;
  int count;
  int ca_idx, n_idx, c_idx, o_idx;
  int linker_n, linker_ca1, linker_ca2;
};

struct ModelInput {
  int amino_type;
  int n;
  std::vector<int> species;
  std::vector<double> positions;
};

struct ModelOutput {
  int n;
  double energy;
  std::vector<double> forces;
};

// 物理常数
constexpr double CONST_AVOGADRO = 6.02214076e23;    // mol^-1

// 长度
constexpr double BOHR2ANGSTROM = 0.529177210544;
constexpr double ANGSTROM2BOHR = 1.0 / BOHR2ANGSTROM;

constexpr double NANOMETER2ANGSTROM = 10.0000000;
constexpr double ANGSTROM2NANOMETER = 0.1000000;

constexpr double BOHR2NANOMETER = BOHR2ANGSTROM * ANGSTROM2NANOMETER;
constexpr double NANOMETER2BOHR = NANOMETER2ANGSTROM * ANGSTROM2BOHR;

constexpr double CENTIMETER2NANOMETER = 1e7;
constexpr double NANOMETER2CENTIMETER = 1 / CENTIMETER2NANOMETER;

// 能量单位
constexpr double HATREE2J = 4.3597447222060e-18;
constexpr double EV2J = 1.602176634e-19;
constexpr double KCAL2KJ = 4.184;

constexpr double HATREE2EV = 27.211386245981;
constexpr double EV2HATREE = 1.0 / HATREE2EV;

constexpr double HATREE2KJ = HATREE2J * CONST_AVOGADRO / 1000;
constexpr double EV2KJ = EV2J * CONST_AVOGADRO / 1000;

constexpr double HATREE2KCAL = HATREE2KJ / KCAL2KJ;
constexpr double EV2KCAL = EV2KJ / KCAL2KJ;

// 力单位：Hatree/Bohr
constexpr double HATREE_BOHR2EV_ANGSTROM = HATREE2EV / BOHR2ANGSTROM;
constexpr double HATREE_BOHR2KCAL_ANGSTROM = HATREE2KCAL / BOHR2ANGSTROM;

constexpr double EV_ANGSTROM2HATREE_BOHR = EV2HATREE * BOHR2ANGSTROM;
constexpr double EV_ANGSTROM2KJ_NANOMETER = EV2KJ * NANOMETER2ANGSTROM;
constexpr double EV_ANGSTROM2KCAL_ANGSTROM = EV2KCAL;

constexpr double KJ_NANOMETER2EV_ANGSTROM = 1 / EV_ANGSTROM2KJ_NANOMETER;

auto PrepareModelFactors() -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>;
const auto ModelFactors = PrepareModelFactors();

inline auto
PrepareModelFactors() -> std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>
{
  auto factors = std::array<std::array<double, 2>, static_cast<int>(Amino::COUNT)>();

  for (std::size_t i = 0; i < factors.size(); ++i) {
    if (AMINONAMES[i] == "ACE_NME") {
      factors[i] = {HATREE2KCAL, HATREE_BOHR2KCAL_ANGSTROM};
    } else {
      factors[i] = {EV2KCAL, EV_ANGSTROM2KCAL_ANGSTROM};
    }
  }
  return factors;
}

#endif

#pragma once
#ifndef LMP_FIX_FRAGMLP_PROXY
#define LMP_FIX_FRAGMLP_PROXY

#include "pair_lj_cut_coul_cut.h"
#include "pair_lj_cut_coul_long.h"

namespace LAMMPS_NS {
class ProxyPairLJCutCoulLong : public PairLJCutCoulLong {
 public:
  // 通过 using 声明把基类的受保护成员提到 public
  using PairLJCutCoulLong::cut_coul;
  using PairLJCutCoulLong::cut_coulsq;
  using PairLJCutCoulLong::cut_lj;
  using PairLJCutCoulLong::cut_ljsq;

  using PairLJCutCoulLong::lj1;
  using PairLJCutCoulLong::lj2;
  using PairLJCutCoulLong::lj3;
  using PairLJCutCoulLong::lj4;
  using PairLJCutCoulLong::offset;
};

class ProxyPairLJCutCoulCut : public PairLJCutCoulCut {
 public:
  using PairLJCutCoulCut::cut_coul;
  using PairLJCutCoulCut::cut_coulsq;
  using PairLJCutCoulCut::cut_lj;
  using PairLJCutCoulCut::cut_ljsq;

  using PairLJCutCoulCut::lj1;
  using PairLJCutCoulCut::lj2;
  using PairLJCutCoulCut::lj3;
  using PairLJCutCoulCut::lj4;
  using PairLJCutCoulCut::offset;
};
}    // namespace LAMMPS_NS

#endif

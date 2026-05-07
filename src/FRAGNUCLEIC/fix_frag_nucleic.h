/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
FixStyle(fragnucleic, FixFragNucleic);
#else

#ifndef LMP_FIX_FRAG_NUCLEIC_H
#define LMP_FIX_FRAG_NUCLEIC_H

#include "fix_nucleic_struc.h"
#include "fix_proxy.h"
#include "fix_topo_matrix.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "group.h"

#include "mpi.h"

namespace LAMMPS_NS {
class FixFragNucleic : public Fix {
 public:
  FixFragNucleic(class LAMMPS *, int, char **);
  ~FixFragNucleic();

  int setmask() override;
  void setup(int) override;
  void min_setup(int) override;
  void min_post_force(int) override;
  void post_force(int) override;

  double compute_scalar() override;
  int pack_reverse_comm(int n, int first, double *buf) override;
  void unpack_reverse_comm(int n, int *list, double *buf) override;

  void init() override;

 private:
  int groupbit;

  void init_model_inference();
  std::string model_prefix;
  std::string model_precision;
  bool model_inited_;

  void init_type_map();
  std::vector<int> type_to_species;
  int model_type_h = FixFragNucleicStruc::MODEL_TYPE_H;
  int model_type_c = FixFragNucleicStruc::MODEL_TYPE_C;
  int model_type_n = FixFragNucleicStruc::MODEL_TYPE_N;
  int model_type_o = FixFragNucleicStruc::MODEL_TYPE_O;
  int model_type_p = FixFragNucleicStruc::MODEL_TYPE_P;
  int model_type_unknown = FixFragNucleicStruc::MODEL_TYPE_UNKNOWN;

  void init_lj_coul_ptr();
  std::size_t matrix_size;
  std::string topo_file;
  std::string target_pair_name;
  TopoMatrix *topo_matrix;

  bool coul_matrix;
  double cut_coul_global, cut_coulsq_global;
  double **cut_coul, **cut_coulsq;
  double **cut_lj, **cut_ljsq;
  double **lj1, **lj2, **lj3, **lj4;
  double **offset;
  double my_special_lj[4];
  double my_special_coul[4];

  void read_info_file(const std::string &filename);
  int center_atom_offset;
  int center_residue_offset;
  std::string info_file;
  std::vector<NucleicInfo> residue_info;

  bool is_C5(int i, int r_unit, tagint *tag);
  void check_local_residue_full(LocalNucleicInfo &res, const NucleicInfo &info);
  void check_local_residue_prev(LocalNucleicInfo &res, const NucleicInfo &info);
  void check_local_residue_post(LocalNucleicInfo &res, const NucleicInfo &info);
  void build_basic_input(MACEInput &input, const std::vector<int> &atom_indices, int anchor_idx,
                         int *type, double **x);
  void add_h_to_input(MACEInput &input, int anchor_idx, int base_idx, int link_idx,
                      double bond_length, double **x);
  void dump_model_input_xyz(const std::string &filename, const MACEInput &input) const;

  using indice = std::vector<int>;
  std::vector<indice> indice_pool;
  std::vector<MACEInput> input_pool;
  std::vector<int> input_factor;

  std::vector<double> frag_force_buff;
  double mlp_energy;
  double pair_energy;
};

inline FixFragNucleic::FixFragNucleic(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg)
{
  model_inited_ = false;

  topo_matrix = nullptr;

  coul_matrix = false;
  cut_coul_global = 0;
  cut_coulsq_global = 0;
  cut_coul = cut_coulsq = nullptr;
  cut_lj = cut_ljsq = nullptr;
  lj1 = lj2 = lj3 = lj4 = nullptr;
  offset = nullptr;

  if (atom->molecular == 0) { error->all(FLERR, "fix fragnucleic require molecular system"); }
  if (narg != 10)
    error->all(
        FLERR,
        "Illegal fix fragnucleic command. Expected 7 custom arguments, exp.: fix ID group-ID "
        "fragnucleic model-prefix model-precision center-atom-offset "
        "center-residue-offset info-file topo-matrix-size topo-matrix-file");

  int igroup = group->find(arg[1]);
  if (igroup == -1) error->all(FLERR, "Group ID does not exist.");
  groupbit = group->bitmask[igroup];

  model_prefix = arg[3];
  model_precision = arg[4];
  center_atom_offset = utils::inumeric(FLERR, arg[5], false, lmp);
  center_residue_offset = utils::inumeric(FLERR, arg[6], false, lmp);
  info_file = arg[7];
  matrix_size = utils::inumeric(FLERR, arg[8], false, lmp);
  topo_file = arg[9];

  topo_matrix = new TopoMatrix(matrix_size);
  int me = comm->me;
  if (me == 0) {
    try {
      topo_matrix->load_from_text(topo_file);
    } catch (const std::exception &e) {
      error->one(FLERR, e.what());
    }
  }
  topo_matrix->broadcast(world, me);

  for (int k = 1; k < 4; k++) {
    my_special_lj[k] = force->special_lj[k];
    my_special_coul[k] = force->special_coul[k];
  }
  my_special_lj[0] = my_special_coul[0] = 1.0;

  scalar_flag = 1;           // 表明产生全局标量能量
  extscalar = 1;             // 表明产生的是广延量
  global_freq = 1;           // 每一帧都调用
  energy_global_flag = 1;    // 表明修正系统总能量
  comm_reverse = 3;          // 设置反向通信会传输3个力分量(x,y,z)
}

inline FixFragNucleic::~FixFragNucleic() {}

inline int FixFragNucleic::setmask()
{
  int mask = 0;
  mask |= FixConst::POST_FORCE;
  mask |= FixConst::MIN_POST_FORCE;
  return mask;
}

inline double FixFragNucleic::compute_scalar()
{
  double global_energy = 0.0;
  double local_energy = mlp_energy + pair_energy;
  MPI_Allreduce(&local_energy, &global_energy, 1, MPI_DOUBLE, MPI_SUM, world);
  return global_energy;
}

inline int FixFragNucleic::pack_reverse_comm(int n, int first, double *buf)
{
  int m = 0;
  int last = first + n;
  for (int i = first; i < last; i++) {
    buf[m++] = frag_force_buff[3 * i + 0];
    buf[m++] = frag_force_buff[3 * i + 1];
    buf[m++] = frag_force_buff[3 * i + 2];
  }
  return m;
}

inline void FixFragNucleic::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = list[i];
    frag_force_buff[3 * j + 0] += buf[m++];
    frag_force_buff[3 * j + 1] += buf[m++];
    frag_force_buff[3 * j + 2] += buf[m++];
  }
}

inline void FixFragNucleic::init()
{
  read_info_file(info_file);
  init_type_map();
  init_lj_coul_ptr();

  if (model_inited_) {
    if (comm->me == 0) {
      utils::logmesg(lmp, "FixFragProtein: Models already loaded, skipping init model.\n");
    }
  } else {
    init_model_inference();
    model_inited_ = true;
  }
}

inline void FixFragNucleic::read_info_file(const std::string &filename)
{
  residue_info.clear();

  std::ifstream infile(filename);
  if (!infile) { error->one(FLERR, fmt::format("Cannot open file: {}", filename)); }

  std::string line;
  while (std::getline(infile, line)) {
    if (line.empty() || line[0] == '#') continue;    // 跳过注释行
    std::istringstream iss(line);
    NucleicInfo res;
    if (!(iss >> res.is_chain_begin >> res.is_chain_end >> res.count >> res.c5_idx >> res.c3c_idx >>
          res.op3_idx)) {
      error->one(FLERR, fmt::format("Invalid line format: {}", line));
    }
    residue_info.push_back(res);
  }
}

inline void FixFragNucleic::init_type_map()
{
  type_to_species.resize(atom->ntypes + 1, model_type_unknown);
  for (int i = 1; i <= atom->ntypes; i++) {
    double m = atom->mass[i];
    if (m < 2.0)
      type_to_species[i] = model_type_h;
    else if (m < 13.0)
      type_to_species[i] = model_type_c;
    else if (m < 15.0)
      type_to_species[i] = model_type_n;
    else if (m < 17.0)
      type_to_species[i] = model_type_o;
    else if (m < 31.0)
      type_to_species[i] = model_type_p;
    else
      type_to_species[i] = model_type_unknown;
  }
}

inline void FixFragNucleic::init_lj_coul_ptr()
{
  Pair *external_pair = force->pair;

  if (auto *ptr = dynamic_cast<PairLJCutCoulLong *>(external_pair)) {
    coul_matrix = false;
    ProxyPairLJCutCoulLong *pair_ptr = static_cast<ProxyPairLJCutCoulLong *>(ptr);
    this->cut_lj = pair_ptr->cut_lj;
    this->cut_ljsq = pair_ptr->cut_ljsq;
    this->cut_coul_global = pair_ptr->cut_coul;
    this->cut_coulsq_global = pair_ptr->cut_coulsq;
    this->lj1 = pair_ptr->lj1;
    this->lj2 = pair_ptr->lj2;
    this->lj3 = pair_ptr->lj3;
    this->lj4 = pair_ptr->lj4;
    this->offset = pair_ptr->offset;
  } else if (auto *ptr = dynamic_cast<PairLJCutCoulCut *>(external_pair)) {
    coul_matrix = true;
    ProxyPairLJCutCoulCut *pair_ptr = static_cast<ProxyPairLJCutCoulCut *>(ptr);
    this->cut_lj = pair_ptr->cut_lj;
    this->cut_ljsq = pair_ptr->cut_ljsq;
    this->cut_coul = pair_ptr->cut_coul;
    this->cut_coulsq = pair_ptr->cut_coulsq;
    this->lj1 = pair_ptr->lj1;
    this->lj2 = pair_ptr->lj2;
    this->lj3 = pair_ptr->lj3;
    this->lj4 = pair_ptr->lj4;
    this->offset = pair_ptr->offset;
  } else {
    error->all(FLERR, "FixFragProtein: Current pair style is not supported.");
  }
}

inline void FixFragNucleic::init_model_inference() {}
}    // namespace LAMMPS_NS
#endif
#endif

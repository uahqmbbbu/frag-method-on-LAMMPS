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
FixStyle(fragprotein, FixFragProtein);
#else

#ifndef LMP_FIX_FRAG_PROTEIN_H
#define LMP_FIX_FRAG_PROTEIN_H

#include "fix_amino_struct.h"
#include "fix_model_manager.h"
#include "fix_model_manager_old.h"
#include "fix_proxy.h"
#include "fix_task_manager.h"
#include "fix_topo_matrix.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "fix.h"
#include "force.h"
#include "group.h"

#include "mpi.h"

namespace LAMMPS_NS {
class FixFragProtein : public Fix {
 public:
  FixFragProtein(class LAMMPS *, int, char **);
  ~FixFragProtein();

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
  // 从输入拿到的
  int groupbit;

  // 模型相关
  int get_local_rank(MPI_Comm world_comm);
  void init_task_manager();
  void init_model_manager();
  std::string model_prefix;
  std::string model_precision;
  std::string infer_mode;
  MLPManager *mlp_manager;
  bool model_inited_;

  // 模型类型映射
  void init_type_map();
  std::vector<int> type_to_species;
  int model_type_h = FixFragProteinStruc::MODEL_TYPE_H;
  int model_type_c = FixFragProteinStruc::MODEL_TYPE_C;
  int model_type_n = FixFragProteinStruc::MODEL_TYPE_N;
  int model_type_o = FixFragProteinStruc::MODEL_TYPE_O;
  int model_type_s = FixFragProteinStruc::MODEL_TYPE_S;
  int model_type_unknown = FixFragProteinStruc::MODEL_TYPE_UNKNOWN;

  // lj/coul相关
  void init_lj_coul_ptr();
  std::size_t matrix_size;
  std::string topo_file;
  std::string target_pair_name;
  TopoMatrix *topo_matrix;

  bool coul_matrix;
  bool cut_outside_zero;
  double cut_coul_global, cut_coulsq_global;
  double **cut_coul, **cut_coulsq;
  double **cut_lj, **cut_ljsq;
  double **lj1, **lj2, **lj3, **lj4;
  double **offset;
  double my_special_lj[4];
  double my_special_coul[4];

  // 分块相关
  void read_info_file(const std::string &filename);
  int center_atom_offset;
  int center_residue_offset;
  std::string info_file;
  std::vector<AminoInfo> residue_info;

  bool is_CA(int i, int r_unit, tagint *tag);
  void check_local_residue(LocalAminoInfo &res, const AminoInfo &info);

  void build_basic_input(ModelInput &input, const std::vector<int> &atom_indices, int amino_type,
                         int anchor_idx, int *type, double **x);
  void add_h_to_input(ModelInput &input, int anchor_idx, int base_idx, int link_idx,
                      double bond_length, double **x);
  void dump_model_input_xyz(const std::string &filename, const ModelInput &input) const;

  using indice = std::vector<int>;
  std::vector<indice> indice_pool;
  std::vector<ModelInput> input_pool;
  std::vector<int> input_factor;
  std::vector<ModelOutput> model_output;

  std::vector<double> frag_force_buff;
  double mlp_energy;
  double pair_energy;
};

inline FixFragProtein::FixFragProtein(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg)
{
  mlp_manager = nullptr;
  model_inited_ = false;

  topo_matrix = nullptr;

  coul_matrix = false;
  coul_outside_zero = false;
  cut_coul_global = 0;
  cut_coulsq_global = 0;
  cut_coul = cut_coulsq = nullptr;
  cut_lj = cut_ljsq = nullptr;
  lj1 = lj2 = lj3 = lj4 = nullptr;
  offset = nullptr;

  if (atom->molecular == 0) { error->all(FLERR, "fix fragprotein require molecular system"); }
  if (narg != 11)
    error->all(
        FLERR,
        "Illegal fix fragprotein command. Expected 8 custom arguments, exp.: fix ID group-ID "
        "fragprotein model-prefix model-precision center-atom-offset "
        "center-residue-offset info-file topo-matrix-size topo-matrix-file inference-mode");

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
  infer_mode = arg[10];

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
  // 强制 [0] 为 1.0，表示无关系时不缩放
  my_special_lj[0] = my_special_coul[0] = 1.0;

  scalar_flag = 1;           // 表明产生全局标量能量
  extscalar = 1;             // 表明产生的是广延量
  global_freq = 1;           // 每一帧都调用
  energy_global_flag = 1;    // 表明修正系统总能量
  comm_reverse = 3;          // 设置反向通信会传输3个力分量(x,y,z)
}

inline FixFragProtein::~FixFragProtein()
{
  delete topo_matrix;
  delete mlp_manager;

  coul_matrix = false;
  cut_coul_global = 0;
  cut_coulsq_global = 0;
  cut_coul = cut_coulsq = nullptr;
  cut_lj = cut_ljsq = nullptr;
  lj1 = lj2 = lj3 = lj4 = nullptr;
  offset = nullptr;
}

inline int FixFragProtein::setmask()
{
  int mask = 0;
  mask |= FixConst::POST_FORCE;
  mask |= FixConst::MIN_POST_FORCE;
  return mask;
}

inline double FixFragProtein::compute_scalar()
{
  double global_energy = 0.0;
  double local_energy = mlp_energy + pair_energy;
  MPI_Allreduce(&local_energy, &global_energy, 1, MPI_DOUBLE, MPI_SUM, world);
  return global_energy;
}

inline int FixFragProtein::pack_reverse_comm(int n, int first, double *buf)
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

inline void FixFragProtein::unpack_reverse_comm(int n, int *list, double *buf)
{
  int m = 0;
  for (int i = 0; i < n; i++) {
    int j = list[i];
    frag_force_buff[3 * j + 0] += buf[m++];
    frag_force_buff[3 * j + 1] += buf[m++];
    frag_force_buff[3 * j + 2] += buf[m++];
  }
}

inline void FixFragProtein::init()
{
  read_info_file(info_file);
  init_type_map();
  init_lj_coul_ptr();

  if (model_inited_) {
    if (comm->me == 0) {
      utils::logmesg(lmp, "FixFragProtein: Models already loaded, skipping init model.\n");
    }
  } else {
    if (infer_mode == "task") {
      init_task_manager();
    } else {
      init_model_manager();
    }
    model_inited_ = true;
  }
}

inline void FixFragProtein::read_info_file(const std::string &filename)
{
  residue_info.clear();

  std::ifstream infile(filename);
  if (!infile) { error->one(FLERR, fmt::format("Cannot open file: {}", filename)); }

  std::string line;
  while (std::getline(infile, line)) {
    if (line.empty() || line[0] == '#') continue;    // 跳过注释行
    std::istringstream iss(line);
    AminoInfo res;
    if (!(iss >> res.amino_type >> res.is_chain_begin >> res.is_chain_end >> res.has_H >>
          res.has_HA >> res.count >> res.ca_idx >> res.n_idx >> res.c_idx >> res.o_idx >>
          res.linker_n >> res.linker_ca1 >> res.linker_ca2)) {
      error->one(FLERR, fmt::format("Invalid line format: {}", line));
    }
    residue_info.push_back(res);
  }
}

inline void FixFragProtein::init_type_map()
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
    else if (m < 33.0)
      type_to_species[i] = model_type_s;
    else
      type_to_species[i] = model_type_unknown;
  }
}

inline void FixFragProtein::init_lj_coul_ptr()
{
  Pair *external_pair = force->pair;

  if (auto *ptr = dynamic_cast<PairLJCutCoulLong *>(external_pair)) {
    coul_matrix = false;
    this->cut_outside_zero = false;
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
    this->cut_outside_zero = true;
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

inline int FixFragProtein::get_local_rank(MPI_Comm world_comm)
{
  MPI_Comm local_comm;
  // 根据共享内存分配通信器，这会自动将同一个节点内的进程划分为一组
  MPI_Comm_split_type(world_comm, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &local_comm);

  int local_rank;
  MPI_Comm_rank(local_comm, &local_rank);
  MPI_Comm_free(&local_comm);
  return local_rank;
}

inline void FixFragProtein::init_task_manager()
{
  try {
    torch::ScalarType dtype = (model_precision == "fp32") ? torch::kFloat32 : torch::kFloat64;
    mlp_manager = new TaskManager(model_prefix, dtype);

    if (comm->me == 0) {
      utils::logmesg(lmp, "FixFragProtein initialize models on all processes success.\n");
    }
  } catch (std::exception &e) {
    error->one(FLERR,
               fmt::format("FixFragProtein: Runtime error during init: {}", e.what()).c_str());
  }
}

inline void FixFragProtein::init_model_manager()
{
  try {
    int device_id = -1;
    if (torch::cuda::is_available()) {
      int gpu_per_node = torch::cuda::device_count();
      if (gpu_per_node > 0) {
        // 获取本进程在当前节点内的编号
        int local_rank = get_local_rank(world);
        // 简单的负载均衡：LocalRank 对应 GPU ID 取模
        device_id = local_rank % gpu_per_node;
      }
    }

    torch::ScalarType dtype = (model_precision == "fp32") ? torch::kFloat32 : torch::kFloat64;

    // 根据infer_mode选择使用新版还是旧版ModelManager
    if (infer_mode == "model_old") {
      mlp_manager = new OldModelManager(device_id, model_prefix, dtype);
    } else {
      mlp_manager = new ModelManager(device_id, model_prefix, dtype);
    }

    utils::logmesg(
        lmp, fmt::format("RANK {}: FixFragProtein initialize models here success.\n", comm->me));
  } catch (std::exception &e) {
    error->one(FLERR,
               fmt::format("FixFragProtein: Runtime error during init: {}", e.what()).c_str());
  }
}
}    // namespace LAMMPS_NS
#endif
#endif

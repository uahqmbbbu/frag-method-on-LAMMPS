/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_frag_nucleic.h"

#include "domain.h"

#include <cmath>

using namespace LAMMPS_NS;

void FixFragNucleic::setup(int vflag)
{
  post_force(vflag);
}

void FixFragNucleic::min_setup(int vflag)
{
  setup(vflag);
}

void FixFragNucleic::min_post_force(int vflag)
{
  post_force(vflag);
}

void FixFragNucleic::post_force(int vflag)
{
  mlp_energy = 0.0;
  pair_energy = 0.0;

  double **x = atom->x;
  double **f = atom->f;
  int *type = atom->type;
  int *mask = atom->mask;
  tagint *tag = atom->tag;
  tagint *molecule = atom->molecule;

  double *q = atom->q;
  double qqrd2e = force->qqrd2e;
  int newton_pair = force->newton_pair;
  int nlocal = atom->nlocal;
  int nall = atom->nlocal + atom->nghost;

  // 初始化力缓冲区
  if (frag_force_buff.size() < 3 * nall) { frag_force_buff.resize(3 * nall * 1.05); }
#pragma omp parallel for
  for (int i = 0; i < 3 * nall; ++i) frag_force_buff[i] = 0.0;

  std::vector<tagint> unique_mols;
#pragma omp parallel
  {
    std::vector<tagint> local_mols;    // 每个线程私有的临时收集器
#pragma omp for nowait
    for (int i = 0; i < nall; ++i) {
      if (!(mask[i] & groupbit)) continue;
      local_mols.push_back(molecule[i]);
    }

#pragma omp critical
    unique_mols.insert(unique_mols.end(), local_mols.begin(), local_mols.end());
  }

  // 排序并去重，建立“紧凑字典”
  std::sort(unique_mols.begin(), unique_mols.end());
  unique_mols.erase(std::unique(unique_mols.begin(), unique_mols.end()), unique_mols.end());

  int res_count = unique_mols.size();
  if (res_count == 0) { goto sync_point; }

  {
    // 二分查找函数
    auto get_res_idx = [&](tagint mid) -> int {
      auto it = std::lower_bound(unique_mols.begin(), unique_mols.end(), mid);
      return (it != unique_mols.end() && *it == mid) ? std::distance(unique_mols.begin(), it) : -1;
    };

    std::vector<LocalNucleicInfo> local_res_list(res_count);

    // local原子不重复，直接原子抢占
#pragma omp parallel
    {
      tagint last_mid = -1;
      int last_idx = -1;
#pragma omp for
      for (int i = 0; i < nlocal; ++i) {
        if (!(mask[i] & groupbit)) continue;
        tagint mid = molecule[i];
        int res_idx;

        // 如果和前一个原子一样，直接复用索引，跳过二分查找
        if (mid == last_mid) {
          res_idx = last_idx;
        } else {
          res_idx = get_res_idx(mid);
          last_mid = mid;
          last_idx = res_idx;
        }

        LocalNucleicInfo &local = local_res_list[res_idx];

        // nlocal 绝对唯一，Relaxed 序足矣
        int pos = __atomic_fetch_add(&local.count, 1, __ATOMIC_RELAXED);
        if (pos < MAX_NUCLEIC_RES_ATOMS) {
          local.atoms[pos] = i;
          local.atom_tags[pos] = tag[i];
        } else {
          error->one(FLERR,
                     " add atom to residue " + std::to_string(mid) + " atom count overflows.");
        }
      }
    }

#pragma omp parallel
    {
      tagint last_mid = -1;
      int last_idx = -1;
#pragma omp for schedule(dynamic, 64)
      for (int i = nlocal; i < nall; ++i) {
        if (!(mask[i] & groupbit)) continue;

        tagint tid = tag[i];
        tagint mid = molecule[i];
        int res_idx;
        if (mid == last_mid) {
          res_idx = last_idx;
        } else {
          res_idx = get_res_idx(mid);
          last_mid = mid;
          last_idx = res_idx;
        }
        if (res_idx == -1) continue;

        LocalNucleicInfo &local = local_res_list[res_idx];

        bool already_in = false;
        for (int j = 0; j < MAX_NUCLEIC_RES_ATOMS; ++j) {
          tagint val = __atomic_load_n(&local.atom_tags[j], __ATOMIC_RELAXED);
          if (val == tid) { break; }

          if (val == 0) {
            tagint expected = 0;
            if (__atomic_compare_exchange_n(&local.atom_tags[j], &expected, tid, false,
                                            __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
              local.atoms[j] = i;
              // 确保 atoms[j] 的赋值先于 count 的增加被观察到
              __atomic_fetch_add(&local.count, 1, __ATOMIC_RELEASE);
              break;
            } else if (expected == tid) {
              break;
            }
          }
        }
      }
    }

#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < res_count; ++i) {
      LocalNucleicInfo &local = local_res_list[i];
      tagint mol_id = molecule[local.atoms[0]];

      int res_in_unit = (mol_id - 1) % center_residue_offset + 1;
      NucleicInfo &info = residue_info[res_in_unit - 1];

      local.is_chain_begin = info.is_chain_begin;
      local.is_chain_end = info.is_chain_end;

      for (int idx = 0; idx < local.count; ++idx) {
        int local_id = local.atoms[idx];
        tagint glocal_id = tag[local_id];
        int id_in_unit = (glocal_id - 1) % center_atom_offset + 1;

        if (id_in_unit == info.c5_idx) {
          local.c5_idx = local_id;
        } else if (id_in_unit == info.c3c_idx) {
          local.c3c_idx = local_id;
        } else if (id_in_unit == info.op3_idx) {
          local.op3_idx = local_id;
        }
      }
    }

    int step_input_count = 0;
    for (int i = 0; i < nlocal; ++i) {
      if (!(mask[i] & groupbit)) continue;
      tagint r_center = molecule[i];
      int res_in_unit = (r_center - 1) % center_residue_offset + 1;
      if (!is_C5(i, res_in_unit, tag)) continue;

      int res_offset = get_res_idx(r_center);
      int res_offset_prev = get_res_idx(r_center - 1);
      int res_offset_post = get_res_idx(r_center + 1);
      int res_offset_prevp = get_res_idx(r_center - 2);
      int res_offset_postp = get_res_idx(r_center + 2);
      if (res_offset == -1 || res_offset_prev == -1 || res_offset_post == -1) continue;

      LocalNucleicInfo &res_main = local_res_list[res_offset];
      LocalNucleicInfo &res_prev = local_res_list[res_offset_prev];
      LocalNucleicInfo &res_post = local_res_list[res_offset_post];
      LocalNucleicInfo &res_prevp = local_res_list[res_offset_prevp];
      LocalNucleicInfo &res_postp = local_res_list[res_offset_postp];
      const NucleicInfo &info_main = residue_info[res_in_unit - 1];
      const NucleicInfo &info_prev = residue_info[res_in_unit - 2];
      const NucleicInfo &info_post = residue_info[res_in_unit];
      const NucleicInfo &info_prevp = residue_info[res_in_unit - 3];
      const NucleicInfo &info_postp = residue_info[res_in_unit + 1];
      check_local_residue_full(res_main, info_main);
      check_local_residue_full(res_prev, info_prev);
      check_local_residue_full(res_post, info_post);
      check_local_residue_prev(res_prevp, info_prevp);
      check_local_residue_post(res_postp, info_postp);

      int slots_needed = (res_post.is_chain_end ? 1 : 2);
      if (step_input_count + slots_needed > input_pool.size()) {
        int new_size =
            std::max(input_pool.size() * 2, (size_t) (step_input_count + slots_needed + 100));
        indice_pool.resize(new_size);
        input_pool.resize(new_size);
        input_factor.resize(new_size);
      }

      indice &capbody_indice = indice_pool[step_input_count];
      MACEInput &capbody_input = input_pool[step_input_count];
      input_factor[step_input_count] = 1.0;
      capbody_indice.clear();
      capbody_indice.reserve(50);
      step_input_count++;

      capbody_indice.insert(capbody_indice.end(), res_prev.atoms, res_prev.atoms + res_prev.count);
      capbody_indice.insert(capbody_indice.end(), res_main.atoms, res_main.atoms + res_main.count);
      capbody_indice.insert(capbody_indice.end(), res_post.atoms, res_post.atoms + res_post.count);

      int center_c5 = res_main.c5_idx;
      build_basic_input(capbody_input, capbody_indice, center_c5, type, x);
      if (!res_prev.is_chain_begin) {
        add_h_to_input(capbody_input, center_c5, res_prev.op3_idx, res_prevp.c3c_idx,
                       FixFragNucleicStruc::OHLength, x);
      }
      if (!res_post.is_chain_end) {
        add_h_to_input(capbody_input, center_c5, res_post.c3c_idx, res_postp.op3_idx,
                       FixFragNucleicStruc::CHLength, x);
      }
    }
  }

sync_point:
  comm->reverse_comm(this, 3);

#pragma omp parallel for
  for (int ii = 0; ii < nlocal; ++ii) {
    f[ii][0] += frag_force_buff[3 * ii + 0];
    f[ii][1] += frag_force_buff[3 * ii + 1];
    f[ii][2] += frag_force_buff[3 * ii + 2];
  }
}

bool FixFragNucleic::is_C5(int i, int r_unit, tagint *tag)
{
  const NucleicInfo &info = residue_info[r_unit - 1];
  tagint id_global = tag[i];
  tagint id_unit = (id_global - 1) % center_atom_offset + 1;
  if (id_unit == info.c5_idx) return true;
  return false;
}

void FixFragNucleic::check_local_residue_full(LocalNucleicInfo &res, const NucleicInfo &info)
{
  for (auto [expected, current, text] : {std::make_tuple(info.c5_idx, res.c5_idx, "C5'"),
                                         std::make_tuple(info.c3c_idx, res.c3c_idx, "C3'"),
                                         std::make_tuple(info.op3_idx, res.op3_idx, "O3'")}) {
    if (expected != -1 && current == -1) {
      tagint mol_id = atom->molecule[res.atoms[0]];
      error->one(FLERR,
                 " final check residue " + std::to_string(mol_id) + " has main chain " + text +
                     " not found.");
    }
  }

  if (res.count != info.count) {
    tagint mol_id = atom->molecule[res.atoms[0]];
    error->one(FLERR,
               " final check residue " + std::to_string(mol_id) + " atom count mismatch, hope: " +
                   std::to_string(info.count) + ", current: " + std::to_string(res.count));
  }
}

void FixFragNucleic::check_local_residue_prev(LocalNucleicInfo &res, const NucleicInfo &info)
{
  if (res.c3c_idx != -1 && info.c3c_idx == -1) {
    tagint mol_id = atom->molecule[res.atoms[0]];
    error->one(FLERR, " check prev residue " + std::to_string(mol_id) + " need C3' but not found.");
  }
}

void FixFragNucleic::check_local_residue_post(LocalNucleicInfo &res, const NucleicInfo &info)
{
  if (res.op3_idx != -1 && info.op3_idx == -1) {
    tagint mol_id = atom->molecule[res.atoms[0]];
    error->one(FLERR,
               " check post residue " + std::to_string(mol_id) +
                   " need OP3(O3' in the previous residue) but not found.");
  }
}

void FixFragNucleic::build_basic_input(MACEInput &input, const std::vector<int> &atom_indices,
                                       int anchor_idx, int *type, double **x)
{
  input.n = atom_indices.size();
  input.species.clear();
  input.positions.clear();
  input.species.reserve(atom_indices.size());
  input.positions.reserve(atom_indices.size() * 3);

  double *x_anchor = x[anchor_idx];

  for (int idx : atom_indices) {
    input.species.push_back(type_to_species[type[idx]]);

    double dx = x[idx][0] - x_anchor[0];
    double dy = x[idx][1] - x_anchor[1];
    double dz = x[idx][2] - x_anchor[2];

    domain->minimum_image(FLERR, dx, dy, dz);

    input.positions.push_back(x_anchor[0] + dx);
    input.positions.push_back(x_anchor[1] + dy);
    input.positions.push_back(x_anchor[2] + dz);
  }
}

void FixFragNucleic::add_h_to_input(MACEInput &input, int anchor_idx, int base_idx, int link_idx,
                                    double bond_length, double **x)
{
  double *x_anchor = x[anchor_idx];

  double d[3];
  d[0] = x[link_idx][0] - x[base_idx][0];
  d[1] = x[link_idx][1] - x[base_idx][1];
  d[2] = x[link_idx][2] - x[base_idx][2];
  domain->minimum_image(FLERR, d[0], d[1], d[2]);

  double dist = sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  double unit_d[3] = {0, 0, 0};
  if (dist > 1e-8) {
    unit_d[0] = d[0] / dist;
    unit_d[1] = d[1] / dist;
    unit_d[2] = d[2] / dist;
  }

  double dr_base[3];
  dr_base[0] = x[base_idx][0] - x[anchor_idx][0];
  dr_base[1] = x[base_idx][1] - x[anchor_idx][1];
  dr_base[2] = x[base_idx][2] - x[anchor_idx][2];
  domain->minimum_image(FLERR, dr_base[0], dr_base[1], dr_base[2]);

  input.species.push_back(FixFragNucleicStruc::MODEL_TYPE_H);
  input.positions.push_back(x_anchor[0] + dr_base[0] + unit_d[0] * bond_length);
  input.positions.push_back(x_anchor[1] + dr_base[1] + unit_d[1] * bond_length);
  input.positions.push_back(x_anchor[2] + dr_base[2] + unit_d[2] * bond_length);

  input.n++;
}

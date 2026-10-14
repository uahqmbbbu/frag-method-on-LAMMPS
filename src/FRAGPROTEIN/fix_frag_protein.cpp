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

#include "fix_frag_protein.h"

#include "domain.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>

using namespace LAMMPS_NS;

void FixFragProtein::setup(int vflag)
{
  post_force(vflag);
}

void FixFragProtein::min_setup(int vflag)
{
  setup(vflag);
}

void FixFragProtein::min_post_force(int vflag)
{
  post_force(vflag);
}

void FixFragProtein::post_force(int vflag)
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

  // 收集当前进程涉及的所有 Molecule ID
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

  // 如果有蛋白残基才开始操作
  {
    // 二分查找函数
    auto get_res_idx = [&](tagint mid) -> int {
      auto it = std::lower_bound(unique_mols.begin(), unique_mols.end(), mid);
      return (it != unique_mols.end() && *it == mid) ? std::distance(unique_mols.begin(), it) : -1;
    };

    std::vector<LocalAminoInfo> local_res_list(res_count);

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

        LocalAminoInfo &local = local_res_list[res_idx];

        // nlocal 绝对唯一，Relaxed 序足矣
        int pos = __atomic_fetch_add(&local.count, 1, __ATOMIC_RELAXED);
        if (pos < MAX_PROTEIN_RES_ATOMS) {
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

        LocalAminoInfo &local = local_res_list[res_idx];

        bool already_in = false;
        for (int j = 0; j < MAX_PROTEIN_RES_ATOMS; ++j) {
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
      LocalAminoInfo &local = local_res_list[i];
      tagint mol_id = molecule[local.atoms[0]];

      int res_in_unit = (mol_id - 1) % center_residue_offset + 1;    // 1-based
      AminoInfo &info = residue_info[res_in_unit - 1];

      local.amino_type = info.amino_type;
      local.is_chain_begin = info.is_chain_begin;
      local.is_chain_end = info.is_chain_end;
      local.has_H = info.has_H;
      local.has_HA = info.has_HA;

      for (int idx = 0; idx < local.count; ++idx) {
        int local_id = local.atoms[idx];
        tagint global_id = tag[local_id];
        int id_in_unit = (global_id - 1) % center_atom_offset + 1;

        if (id_in_unit == info.ca_idx) {
          local.ca_idx = local_id;
        } else if (id_in_unit == info.n_idx) {
          local.n_idx = local_id;
        } else if (id_in_unit == info.c_idx) {
          local.c_idx = local_id;
        } else if (id_in_unit == info.o_idx) {
          local.o_idx = local_id;
        } else if (id_in_unit == info.linker_n) {
          local.linker_n = local_id;
        } else if (id_in_unit == info.linker_ca1) {
          local.linker_ca1 = local_id;
        } else if (id_in_unit == info.linker_ca2) {
          local.linker_ca2 = local_id;
        }
      }
    }

    // 准备该轮的 模型输入
    int step_input_count = 0;
    for (int i = 0; i < nlocal; ++i) {

      // 过滤条件：只有当前原子是本地原子、为CA才算，保证以其为中心的残基为的计算在分布式下不重复
      // CA原子为标准自动过滤ACE和NME
      if (!(mask[i] & groupbit)) continue;
      tagint r_center = molecule[i];
      int res_in_unit = (r_center - 1) % center_residue_offset + 1;    // 1-based
      if (!is_CA(i, res_in_unit, tag)) continue;
      // utils::logmesg(lmp, fmt::format("Atom {} is CA atom of residue {}.\n", tag[i], r_center));
      int res_offset = get_res_idx(r_center);
      int res_offset_prev = get_res_idx(r_center - 1);
      int res_offset_post = get_res_idx(r_center + 1);
      if (res_offset == -1 || res_offset_prev == -1 || res_offset_post == -1) continue;

      LocalAminoInfo &res_main = local_res_list[res_offset];
      LocalAminoInfo &res_prev = local_res_list[res_offset_prev];
      LocalAminoInfo &res_post = local_res_list[res_offset_post];
      const AminoInfo &info_main = residue_info[res_in_unit - 1];
      const AminoInfo &info_prev = residue_info[res_in_unit - 2];
      const AminoInfo &info_post = residue_info[res_in_unit];
      check_local_residue(res_main, info_main);
      check_local_residue(res_prev, info_prev);
      check_local_residue(res_post, info_post);

      // 确定本迭代需要几个输入槽，积极扩增
      int slots_needed = (res_post.is_chain_end ? 1 : 2);
      if (step_input_count + slots_needed > input_pool.size()) {
        int new_size =
            std::max(input_pool.size() * 2, (size_t) (step_input_count + slots_needed + 100));
        indice_pool.resize(new_size);
        input_pool.resize(new_size);
        input_factor.resize(new_size);
      }

      // 先制peptide
      indice &peptide_indice = indice_pool[step_input_count];
      ModelInput &peptide_input = input_pool[step_input_count];
      input_factor[step_input_count] = 1;
      peptide_indice.clear();
      peptide_indice.reserve(40);
      step_input_count++;

      if (res_prev.is_chain_begin) {
        // 前一个残基是ACE，全部加入
        peptide_indice.insert(peptide_indice.end(), res_prev.atoms,
                              res_prev.atoms + res_prev.count);
      } else {
        peptide_indice.emplace_back(res_prev.c_idx);
        peptide_indice.emplace_back(res_prev.o_idx);
        peptide_indice.emplace_back(res_prev.ca_idx);
      }
      // 本残基全部加入
      peptide_indice.insert(peptide_indice.end(), res_main.atoms, res_main.atoms + res_main.count);
      if (res_post.is_chain_end) {
        // 后一个残基是NME，全部加入
        peptide_indice.insert(peptide_indice.end(), res_post.atoms,
                              res_post.atoms + res_post.count);
      } else {
        peptide_indice.emplace_back(res_post.n_idx);
        peptide_indice.emplace_back(res_post.ca_idx);
        if (info_post.has_H) { peptide_indice.emplace_back(res_post.linker_n); }
      }

      int center_ca = res_main.ca_idx;
      build_basic_input(peptide_input, peptide_indice, res_main.amino_type, center_ca, type, x);
      if (!res_prev.is_chain_begin) {
        add_h_to_input(peptide_input, center_ca, res_prev.ca_idx, res_prev.n_idx,
                       FixFragProteinStruc::CHLength, x);
        add_h_to_input(peptide_input, center_ca, res_prev.ca_idx, res_prev.linker_ca1,
                       FixFragProteinStruc::CHLength, x);
        add_h_to_input(peptide_input, center_ca, res_prev.ca_idx, res_prev.linker_ca2,
                       FixFragProteinStruc::CHLength, x);
      }
      if (!res_post.is_chain_end) {
        if (!info_post.has_H) {
          add_h_to_input(peptide_input, center_ca, res_post.n_idx, res_post.linker_n,
                         FixFragProteinStruc::NHLength, x);
        }
        add_h_to_input(peptide_input, center_ca, res_post.ca_idx, res_post.c_idx,
                       FixFragProteinStruc::CHLength, x);
        add_h_to_input(peptide_input, center_ca, res_post.ca_idx, res_post.linker_ca1,
                       FixFragProteinStruc::CHLength, x);
        add_h_to_input(peptide_input, center_ca, res_post.ca_idx, res_post.linker_ca2,
                       FixFragProteinStruc::CHLength, x);
      }

      // dump_model_input_xyz("./debug/pep-" + std::to_string(r_center) + ".xyz", peptide_input);

      // 后制ace-nme
      if (res_post.is_chain_end) {
        continue;    // 后一个残基是NME，那就是没有可供重叠的，跳过
      }
      indice &acenme_indice = indice_pool[step_input_count];
      ModelInput &acenme_input = input_pool[step_input_count];
      input_factor[step_input_count] = -1;
      step_input_count++;
      acenme_indice.clear();
      acenme_indice.reserve(40);

      acenme_indice.emplace_back(res_main.ca_idx);
      acenme_indice.emplace_back(res_main.c_idx);
      acenme_indice.emplace_back(res_main.o_idx);
      acenme_indice.emplace_back(res_post.n_idx);
      acenme_indice.emplace_back(res_post.ca_idx);
      if (info_post.has_H) { acenme_indice.emplace_back(res_post.linker_n); }

      build_basic_input(acenme_input, acenme_indice, static_cast<int>(Amino::ACE_NME), center_ca,
                        type, x);
      add_h_to_input(acenme_input, center_ca, res_main.ca_idx, res_main.n_idx,
                     FixFragProteinStruc::CHLength, x);
      add_h_to_input(acenme_input, center_ca, res_main.ca_idx, res_main.linker_ca1,
                     FixFragProteinStruc::CHLength, x);
      add_h_to_input(acenme_input, center_ca, res_main.ca_idx, res_main.linker_ca2,
                     FixFragProteinStruc::CHLength, x);
      if (!info_post.has_H) {
        add_h_to_input(acenme_input, center_ca, res_post.n_idx, res_post.linker_n,
                       FixFragProteinStruc::NHLength, x);
      }
      add_h_to_input(acenme_input, center_ca, res_post.ca_idx, res_post.c_idx,
                     FixFragProteinStruc::CHLength, x);
      add_h_to_input(acenme_input, center_ca, res_post.ca_idx, res_post.linker_ca1,
                     FixFragProteinStruc::CHLength, x);
      add_h_to_input(acenme_input, center_ca, res_post.ca_idx, res_post.linker_ca2,
                     FixFragProteinStruc::CHLength, x);

      // dump_model_input_xyz("./debug/an-" + std::to_string(r_center) + ".xyz", acenme_input);
    }

    // 有了完整的indice_pool和input_pool，开始计算碎片的 MLP energy和扣去的pair energy

    // 让模型计算每个片段的MLP能量
    model_output.clear();
    model_output.resize(step_input_count);
    mlp_manager->ProcessBatch(&input_pool[0], step_input_count, model_output);

#pragma omp parallel for reduction(+ : mlp_energy) schedule(dynamic)
    for (int idx = 0; idx < step_input_count; ++idx) {
      double factor = input_factor[idx];
      mlp_energy += factor * model_output[idx].energy;

      const std::vector<int> &indices = indice_pool[idx];
      const std::vector<double> &forces = model_output[idx].forces;
      int n = indices.size();
      for (int k = 0; k < n; ++k) {
        int atom = indices[k];
        double fx = factor * forces[3 * k + 0];
        double fy = factor * forces[3 * k + 1];
        double fz = factor * forces[3 * k + 2];
#pragma omp atomic
        frag_force_buff[3 * atom + 0] += fx;
#pragma omp atomic
        frag_force_buff[3 * atom + 1] += fy;
#pragma omp atomic
        frag_force_buff[3 * atom + 2] += fz;
      }

      /*
    std::cout << "Energy: " << output[idx].energy << "\n";
    for (std::size_t i = 0; i < output[idx].n; ++i) {
      std::cout << std::setw(12) << output[idx].forces[3 * i + 0] << "  " << std::setw(12)
                << output[idx].forces[3 * i + 1] << "  " << std::setw(12)
                << output[idx].forces[3 * i + 2] << "\n";
    }
    std::cout << std::endl;
    */
    }

    // 计算每个片段内的 LJ/Coul 相互作用
    struct SpecialFactors {
      double lj, coul;
    };
    auto get_special_factor = [&](int i, int j, double *lj_special,
                                  double *coul_special) -> SpecialFactors {
      // 获取全局标签 (1-based)
      tagint tag_i = tag[i];
      tagint tag_j = tag[j];
      if (tag_i <= 0 || tag_j <= 0 ||
          ((tag_i - 1) / center_atom_offset != (tag_j - 1) / center_atom_offset)) {
        return {1.0, 1.0};
      }

      tagint local_tag_i = (tag_i - 1) % center_atom_offset;
      tagint local_tag_j = (tag_j - 1) % center_atom_offset;
      if (local_tag_i >= matrix_size || local_tag_j >= matrix_size) { return {1.0, 1.0}; }

      uint8_t rel = topo_matrix->get_relation(local_tag_i, local_tag_j);
      return {lj_special[rel], coul_special[rel]};
    };

#pragma omp parallel for reduction(+ : pair_energy) schedule(static)
    for (int idx = 0; idx < step_input_count; ++idx) {
      const std::vector<int> &indices = indice_pool[idx];
      double factor = input_factor[idx];
      int ni = indices.size();
      for (int ii = 0; ii < ni; ++ii) {
        int i = indices[ii];
        double qtmp = q[i];
        double xtmp = x[i][0];
        double ytmp = x[i][1];
        double ztmp = x[i][2];

        for (int jj = ii + 1; jj < ni; ++jj) {
          int j = indices[jj];
          double delx = xtmp - x[j][0];
          double dely = ytmp - x[j][1];
          double delz = ztmp - x[j][2];
          domain->minimum_image(FLERR, delx, dely, delz);
          double rsq = delx * delx + dely * dely + delz * delz;
          double r2inv = 1.0 / rsq;

          int itype = type[i];
          int jtype = type[j];
          if (itype > jtype) std::swap(itype, jtype);

          // pair_cut_ljsq = cut_lj[itype][jtype] * cut_lj[itype][jtype];
          double pair_cut_ljsq = cut_ljsq[itype][jtype];
          double pair_cut_coulsq = cut_coul_global * cut_coul_global;
          if (coul_matrix) { pair_cut_coulsq = cut_coulsq[itype][jtype]; }

          double evdwl, ecoul;
          double forcelj, forcecoul, fpair;

          if (rsq < pair_cut_ljsq) {
            double r6inv = r2inv * r2inv * r2inv;
            evdwl = r6inv * (lj3[itype][jtype] * r6inv - lj4[itype][jtype]) - offset[itype][jtype];
            forcelj = r6inv * (lj1[itype][jtype] * r6inv - lj2[itype][jtype]);
          } else {
            evdwl = forcelj = 0.0;
          }

          if (rsq > pair_cut_coulsq && cut_outside_zero) {
            ecoul = forcecoul = 0.0;
          } else {
            double r = std::sqrt(rsq);
            double qq_prod = qtmp * q[j];
            ecoul = qqrd2e * qq_prod / r;
            forcecoul = ecoul;
          }

          auto sp = get_special_factor(i, j, my_special_lj, my_special_coul);
          fpair = -factor * (sp.lj * forcelj + sp.coul * forcecoul) * r2inv;
          evdwl *= -factor * sp.lj;
          ecoul *= -factor * sp.coul;

          // clang-format off
        /*
        tagint ti = tag[i];
        tagint tj = tag[j];
        if (ti > tj) std::swap(ti, tj);
        std::cout << std::left << std::setw(4) << ti << " "
                  << std::left << std::setw(4) << tj << " "
                  << std::fixed << std::setw(5) << std::setprecision(3) << std::sqrt(rsq) << " "
                  << std::right << std::setw(12) << std::setprecision(7) << evdwl << " "
                  << std::right << std::setw(12) << std::setprecision(7) << ecoul
                  << std::endl;
        */
// clang-format on

// 累加到力缓冲区而不是直接加到atom->f
#pragma omp atomic
          frag_force_buff[3 * i + 0] += delx * fpair;
#pragma omp atomic
          frag_force_buff[3 * i + 1] += dely * fpair;
#pragma omp atomic
          frag_force_buff[3 * i + 2] += delz * fpair;
#pragma omp atomic
          frag_force_buff[3 * j + 0] -= delx * fpair;
#pragma omp atomic
          frag_force_buff[3 * j + 1] -= dely * fpair;
#pragma omp atomic
          frag_force_buff[3 * j + 2] -= delz * fpair;

          pair_energy += evdwl + ecoul;
        }
      }
    }
  }

  // 执行反向通信，将幽灵原子的力传回拥有者进程
sync_point:
  comm->reverse_comm(this, 3);

  // 将缓冲区中的力累加到本地原子的atom->f上
#pragma omp parallel for
  for (int ii = 0; ii < nlocal; ++ii) {
    f[ii][0] += frag_force_buff[3 * ii + 0];
    f[ii][1] += frag_force_buff[3 * ii + 1];
    f[ii][2] += frag_force_buff[3 * ii + 2];
  }
}

bool FixFragProtein::is_CA(int i, int r_unit, tagint *tag)
{
  const AminoInfo &info = residue_info[r_unit - 1];
  tagint id_global = tag[i];
  tagint id_unit = (id_global - 1) % center_atom_offset + 1;
  if (id_unit == info.ca_idx) return true;
  return false;
}

void FixFragProtein::check_local_residue(LocalAminoInfo &res, const AminoInfo &info)
{
  for (auto [expected, current, text] :
       {std::make_tuple(info.ca_idx, res.ca_idx, "CA"), std::make_tuple(info.n_idx, res.n_idx, "N"),
        std::make_tuple(info.c_idx, res.c_idx, "C"), std::make_tuple(info.o_idx, res.o_idx, "O"),
        std::make_tuple(info.linker_n, res.linker_n, "Atom on N"),
        std::make_tuple(info.linker_ca1, res.linker_ca1, "Atom1 on CA"),
        std::make_tuple(info.linker_ca2, res.linker_ca2, "Atom2 on CA")}) {

    if (expected != -1 && current == -1) {
      tagint mol_id = atom->molecule[res.atoms[0]];
      error->one(FLERR,
                 " final check residue " + std::to_string(mol_id) + " has main chain " + text +
                     " not found, expected residue type: " + std::to_string(info.amino_type) +
                     ", actual: " + std::to_string(res.amino_type));
    }
  }

  if (res.count != info.count) {
    tagint mol_id = atom->molecule[res.atoms[0]];
    error->one(FLERR,
               " final check residue " + std::to_string(mol_id) + " atom count mismatch, hope: " +
                   std::to_string(info.count) + ", current: " + std::to_string(res.count));
  }
}

void FixFragProtein::build_basic_input(ModelInput &input, const std::vector<int> &atom_indices,
                                       int amino_type, int anchor_idx, int *type, double **x)
{
  input.amino_type = amino_type;
  input.n = atom_indices.size();
  input.species.clear();
  input.positions.clear();
  input.species.reserve(atom_indices.size() + 7);
  input.positions.reserve(atom_indices.size() * 3 + 21);

  // 获取锚点（中心 CA）的原始坐标
  double *x_anchor = x[anchor_idx];

  for (int idx : atom_indices) {
    input.species.push_back(type_to_species[type[idx]]);

    // 计算相对于锚点的原始位移
    double dx = x[idx][0] - x_anchor[0];
    double dy = x[idx][1] - x_anchor[1];
    double dz = x[idx][2] - x_anchor[2];

    // 关键：缝合 PBC 断裂
    // domain->minimum_image 是 LAMMPS 内置函数，它会根据当前 Box 长度
    // 自动将 dx, dy, dz 修正为物理上的最小值（比如把 115.11 修正为 0.11）
    domain->minimum_image(FLERR, dx, dy, dz);

    // 将修正后的“物理连续坐标”存入 input
    input.positions.push_back(x_anchor[0] + dx);
    input.positions.push_back(x_anchor[1] + dy);
    input.positions.push_back(x_anchor[2] + dz);
  }
}

void FixFragProtein::add_h_to_input(ModelInput &input, int anchor_idx, int base_idx, int link_idx,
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

  // 原地重算 base 原子相对于锚点 CA 的“整流位置”
  // 这是为了确保加出来的 H 和 build_basic_input 产生的其他原子在同一个坐标空间内
  double dr_base[3];
  dr_base[0] = x[base_idx][0] - x[anchor_idx][0];
  dr_base[1] = x[base_idx][1] - x[anchor_idx][1];
  dr_base[2] = x[base_idx][2] - x[anchor_idx][2];
  domain->minimum_image(FLERR, dr_base[0], dr_base[1], dr_base[2]);

  input.species.push_back(FixFragProteinStruc::MODEL_TYPE_H);
  input.positions.push_back(x_anchor[0] + dr_base[0] + unit_d[0] * bond_length);
  input.positions.push_back(x_anchor[1] + dr_base[1] + unit_d[1] * bond_length);
  input.positions.push_back(x_anchor[2] + dr_base[2] + unit_d[2] * bond_length);

  input.n++;
}

void FixFragProtein::dump_model_input_xyz(const std::string &filename,
                                          const ModelInput &input) const
{
  std::size_t n = input.species.size();
  if (input.positions.size() != 3 * n) {
    error->one(FLERR, "ModelInput positions size mismatch");
    return;
  }

  std::ofstream fout(filename);
  if (!fout) {
    error->one(FLERR, "Cannot open file for writing XYZ: " + filename);
    return;
  }

  std::map<int, std::string> type2element = {{model_type_h, "H"}, {model_type_c, "C"},
                                             {model_type_n, "N"}, {model_type_o, "O"},
                                             {model_type_s, "S"}, {model_type_unknown, "X"}};

  fout << n << "\n";
  fout << "Generated from ModelInput\n";
  fout << std::fixed << std::setprecision(3);
  for (std::size_t i = 0; i < n; ++i) {
    int t = input.species[i];
    std::string elem = "X";
    auto it = type2element.find(t);
    if (it != type2element.end()) { elem = it->second; }
    fout << std::setw(2) << elem << " " << std::setw(8) << input.positions[3 * i + 0] << " "
         << std::setw(8) << input.positions[3 * i + 1] << " " << std::setw(8)
         << input.positions[3 * i + 2] << "\n";
  }
  fout << std::flush;
}

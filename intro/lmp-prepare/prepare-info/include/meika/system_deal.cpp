#include "system_deal.hpp"
#include <cmath>
#include <iomanip>
#include <set>
using namespace std;

namespace tools {} // namespace tools

namespace pdb {
auto Atom::Output(std::ostream &buffer) const -> void {
    buffer << tools::FillWidth("ATOM", 6, 0, 1)
           << tools::FillWidth(index + 1, 5, 1, 1) << " "
           << tools::FillWidth(name, 4, 1, 1) << " "
           << tools::FillWidth(res_name, 3, 1, 1) << " "
           << tools::FillWidth(chain, 1, 1, 1)
           << tools::FillWidth(res_index + 1, 4, 1, 1) << "    "
           << tools::FillWidth(x, 8, 1, 3) << tools::FillWidth(y, 8, 1, 3)
           << tools::FillWidth(z, 8, 1, 3)
           << tools::FillWidth(occupancy, 6, 1, 2)
           << tools::FillWidth(temp_factor, 6, 1, 2) << "      "
           << "    " << tools::FillWidth(element, 2, 1, 1)
           << tools::FillWidth("  ", 2, 1, 1) << "\n";
}

auto ReadPdb2Atom(tools::span<std::string> pdb) -> std::vector<Atom> {
    vector<Atom> atoms;
    atoms.reserve(pdb.size());
    size_t _atom_num = 0;

    for (size_t i = 0; i < pdb.size(); ++i) {
        string &line = pdb[i];
        if (line.compare(0, 4, "ATOM") == 0) {
            Atom atom;
            atom.index = _atom_num++;

            istringstream atom_name_stream(line.substr(12, 4));
            atom_name_stream >> atom.name;

            istringstream res_name_stream(line.substr(17, 3));
            res_name_stream >> atom.res_name;

            atom.chain = line.substr(21, 1);

            atom.res_index = std::stoul(line.substr(22, 4));

            atom.x = std::stod(line.substr(30, 8));
            atom.y = std::stod(line.substr(38, 8));
            atom.z = std::stod(line.substr(46, 8));
            atom.occupancy = std::stod(line.substr(54, 6));
            atom.temp_factor = std::stod(line.substr(60, 6));

            if (line.size() < 79) {
                atom.element = tools::RemoveNonAlpha(atom.name);
            } else {
                istringstream atom_type_stream(line.substr(76, 2));
                atom_type_stream >> atom.element;
            }
            atoms.push_back(std::move(atom));
        }
    }
    return atoms;
}

auto ReadPdb2Atom(const std::string &filename) -> std::vector<Atom> {
    ifstream pdb(filename);
    if (!pdb.is_open()) {
        cerr << "Error: Unable to open file: " << filename << endl;
    }
    vector<string> data;
    string line;
    while (getline(pdb, line)) { data.push_back(std::move(line)); }
    return ReadPdb2Atom(tools::span<string>(data));
}

auto AtomIndexClean(std::vector<Atom> &atoms) -> void {
    for (size_t i = 0; i < atoms.size(); ++i) { atoms[i].index = i; }
}

auto ResidueNameClean(std::vector<Atom> &atoms) -> void {
    for (auto &atom : atoms) {
        atom.res_name = tools::RemoveNonAlpha(atom.res_name);
    }
}

auto ResidueIndexClean(std::vector<Atom> &atoms) -> void {
    size_t clean_index = 0;
    size_t pre_index = atoms[0].res_index;
    for (size_t i = 0; i < atoms.size(); ++i) {
        if (atoms[i].res_index == pre_index) {
            atoms[i].res_index = clean_index;
        } else {
            pre_index = atoms[i].res_index;
            atoms[i].res_index = ++clean_index;
        }
    }
}
} // namespace pdb

namespace amber {
auto ReadParmAtomName(std::ifstream &parm, const size_t number)
    -> std::vector<std::string> {
    vector<string> data;
    string line;
    while (getline(parm, line)) {
        if (line.find("%FLAG ATOM_NAME") != string::npos) {
            getline(parm, line);
            break;
        }
    }
    while (data.size() < number and getline(parm, line)) {
        for (size_t i = 0; i < line.size() / 4; ++i) {
            data.emplace_back(tools::RemoveNonAlpha(line.substr(4 * i, 4)));
        }
    }
    return data;
}

auto ReadPrmtop(const std::string &parm_path) -> FFParm {
    ifstream parm(parm_path);
    string line;

    size_t n_atom, n_type;
    while (getline(parm, line)) {
        if (line.find("%FLAG POINTERS") != string::npos) {
            getline(parm, line);
            getline(parm, line);
            istringstream iss(line);
            iss >> n_atom;
            iss >> n_type;
            break;
        }
    }

    vector<string> atom_name = ReadParmAtomName(parm, n_atom);

    vector<double> charges = ReadParm<double>(parm, n_atom, "%FLAG CHARGE");
    for (auto &charge : charges) charge = charge / constants::Factor_au2amber;

    const size_t n_atom_type = n_atom;
    vector<int> atom_type_index =
        ReadParm<int>(parm, n_atom_type, "%FLAG ATOM_TYPE_INDEX");

    const size_t n_nonbonded = n_type * n_type;
    vector<int> nonbonded_parm_index =
        ReadParm<int>(parm, n_nonbonded, "%FLAG NONBONDED_PARM_INDEX");

    const size_t n_lj_acoef = n_type * (n_type + 1) / 2;
    vector<double> lj_acoef =
        ReadParm<double>(parm, n_lj_acoef, "%FLAG LENNARD_JONES_ACOEF");

    const size_t n_lj_bcoef = n_type * (n_type + 1) / 2;
    vector<double> lj_bcoef =
        ReadParm<double>(parm, n_lj_bcoef, "%FLAG LENNARD_JONES_BCOEF");

    return {n_atom,   n_type,          atom_name,
            charges,  atom_type_index, nonbonded_parm_index,
            lj_acoef, lj_bcoef};
}

auto ReadRestart(const std::string &restart, const size_t atom_number)
    -> std::vector<double> {
    ifstream rst(restart);
    string line;
    vector<double> data;
    data.reserve(3 * atom_number + 3);

    getline(rst, line);
    getline(rst, line);
    for (size_t i = 0; i < 3 * atom_number + 3; ++i) {
        double _data;
        rst >> _data;
        data.push_back(std::move(_data));
    }
    return data;
}

auto ReadTraj(const std::string &trajactory, const size_t atom_number,
              const size_t frame_number) -> std::vector<std::vector<double>> {
    ifstream traj(trajactory);
    string line;
    vector<vector<double>> data;
    data.reserve(frame_number);

    getline(traj, line);
    for (size_t i = 0; i < frame_number; ++i) {
        for (size_t j = 0; j < 3 * atom_number + 3; ++j) {
            double _data;
            traj >> _data;
            data[i].push_back(std::move(_data));
        }
    }
    return data;
}

auto ParmFrame2XyzAtom(const FFParm &parm, const std::vector<double> &frame)
    -> std::vector<xyz::Atom> {
    vector<xyz::Atom> atoms;
    atoms.reserve(parm.n_atom);

    for (size_t i = 0; i < parm.n_atom; ++i) {
        atoms.emplace_back(parm.atom_name[i], frame[3 * i], frame[3 * i + 1],
                           frame[3 * i + 2]);
    }
    return atoms;
}

auto ParmFrames2XyzAtom(const FFParm &parm,
                        const std::vector<std::vector<double>> &frames)
    -> std::vector<std::vector<xyz::Atom>> {
    vector<vector<xyz::Atom>> frames_atoms;
    frames_atoms.reserve(frames.size());

    for (size_t i = 0; i < frames.size(); ++i) {
        frames_atoms.emplace_back(ParmFrame2XyzAtom(parm, frames[i]));
    }
    return frames_atoms;
}

auto ParmFrame2PdbAtom(const FFParm &parm, const vector<double> &frame)
    -> vector<pdb::Atom> {
    vector<pdb::Atom> atoms;
    atoms.reserve(parm.n_atom);
    return atoms;
}

} // namespace amber
namespace property {
auto AtomSquareDistance(const double x1, const double y1, const double z1,
                        const double x2, const double y2, const double z2)
    -> double {
    return tools::SquareSum(x1 - x2, y1 - y2, z1 - z2);
}

auto AtomSquareDistance(const xyz::Atom &a, const xyz::Atom &b) -> double {
    return AtomSquareDistance(a.x, a.y, a.z, b.x, b.y, b.z);
}

auto AtomSquareDistance(const pdb::Atom &a, const pdb::Atom &b) -> double {
    return AtomSquareDistance(a.x, a.y, a.z, b.x, b.y, b.z);
}

auto AtomElecEnergy(const double charge1, const double charge2,
                    const double square_distance) -> double {
    return charge1 * charge2 / sqrt(square_distance) / constants::Factor_A2Bohr;
}

auto AtomElecEnergy(const pdb::Atom &a, const pdb::Atom &b) -> double {
    const double square_distance = AtomSquareDistance(a, b);
    return AtomElecEnergy(a.charge, b.charge, square_distance);
}

auto AtomVdwEnergy(const amber::FFParm &parm, const double square_distance,
                   const size_t atom1, const size_t atom2) -> double {
    const double distance_pow6 = pow(square_distance, 3);
    const double distance_pow12 = pow(distance_pow6, 2);
    const double iacj = parm.n_type * (parm.atom_type_index[atom1] - 1);
    const double ic =
        parm.nonbonded_parm_index[iacj + parm.atom_type_index[atom2] - 1];
    const double energy = parm.lj_acoef[ic - 1] / distance_pow12 -
                          parm.lj_bcoef[ic - 1] / distance_pow6;
    return energy / 627.51;
}
} // namespace property

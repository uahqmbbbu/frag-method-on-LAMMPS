#ifndef SYSTEMDEAL_HPP
#define SYSTEMDEAL_HPP
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// universal tools
namespace tools {
// template for callback
template <typename Callable, typename... Args> auto CallFunc(Callable &&f, Args &&...args) -> void {
    std::forward<Callable>(f)(std::forward<Args>(args)...);
}

// template for square sum
template <typename T> auto SquareOne(T &&value) -> decltype(value * value) { return value * value; }

template <typename... Args>
auto SquareSum(Args &&...args) ->
    typename std::common_type<decltype(SquareOne(std::declval<Args>()))...>::type {
    using result_type =
        typename std::common_type<decltype(SquareOne(std::declval<Args>()))...>::type;
    result_type result = 0;
    (void)std::initializer_list<int>{(result += SquareOne(std::forward<Args>(args)), 0)...};
    return result;
}

template <typename T>
auto SquareSum(span<T> data) -> decltype(std::declval<T>() * std::declval<T>()) {
    using result_type = decltype(std::declval<T>() * std::declval<T>());
    result_type result = 0;
    for (const auto &value : data) { result += value * value; }
    return result;
}

// template for remove non-alpha characters
template <typename T> auto RemoveNonAlpha(T &&input) -> std::string {
    std::string output;
    if (std::is_same<typename std::decay<T>::type, std::string>::value) {
        for (const auto &ch : std::forward<T>(input)) {
            if (std::isalpha(static_cast<unsigned char>(ch))) { output += ch; }
        }
    }
    return output;
}

// template for format output
template <typename T> auto OutputOne(std::ostream &buffer, T &&content) -> void {
    buffer << std::forward<T>(content);
}
template <typename T, typename... Args>
auto Output2Buffer(std::ostream &buffer, T &&first, Args &&...rest) -> void {
    OutputOne(buffer, std::forward<T>(first));
    (void)std::initializer_list<int>{
        (buffer << ' ', OutputOne(buffer, std::forward<Args>(rest)), 0)...};
    buffer << std::endl;
}
} // namespace tools

namespace pdb {
auto AtomIndexClean(std::vector<Atom> &atoms) -> void;
auto ResidueNameClean(std::vector<Atom> &atoms) -> void;
auto ResidueIndexClean(std::vector<Atom> &atoms) -> void;
} // namespace pdb

namespace amber {
struct FFParm {
    size_t n_atom;
    size_t n_type;
    std::vector<std::string> atom_name;
    std::vector<Real> charges;
    std::vector<int> atom_type_index;
    std::vector<int> nonbonded_parm_index;
    std::vector<Real> lj_acoef;
    std::vector<Real> lj_bcoef;
};

template <typename T>
auto ReadParm(std::ifstream &parm, const size_t number, const std::string feature) ->
    typename std::enable_if<std::is_arithmetic<T>::value, std::vector<T>>::type {
    std::vector<T> data;
    std::string line;
    while (getline(parm, line)) {
        if (line.find(feature) != std::string::npos) {
            getline(parm, line);
            break;
        }
    }
    while (data.size() < number and std::getline(parm, line)) {
        std::istringstream iss(line);
        T _value;
        while (iss >> _value and data.size() < number) { data.push_back(std::move(_value)); }
    }
    return data;
}

auto ReadParmAtomName(std::ifstream &parm, const size_t number) -> std::vector<std::string>;
auto ReadPrmtop(const std::string &parm_path) -> FFParm;
auto ReadRestart(const std::string &restart) -> std::vector<Real>;
auto ReadTraj(const std::string &trajactory, const size_t atom_number, const size_t frame_number)
    -> std::vector<std::vector<Real>>;

auto ParmFrame2XyzAtom(const FFParm &parm, const std::vector<Real> &frame)
    -> std::vector<xyz::Atom>;
auto ParmFrames2XyzAtom(const FFParm &parm, const std::vector<std::vector<Real>> &frames)
    -> std::vector<std::vector<xyz::Atom>>;
auto ParmFrame2PdbAtom(const FFParm &parm, const std::vector<Real> &frame)
    -> std::vector<pdb::Atom>;
} // namespace amber

namespace property {
auto AtomSquareDistance(const Real x1, const Real y1, const Real z1, const Real x2, const Real y2,
                        const Real z2) -> Real;
auto AtomSquareDistance(const xyz::Atom &a, const xyz::Atom &b) -> Real;
auto AtomSquareDistance(const pdb::Atom &a, const pdb::Atom &b) -> Real;
auto AtomElecEnergy(const Real charge1, const Real charge2, const Real square_distance) -> Real;
auto AtomElecEnergy(const pdb::Atom &a, const pdb::Atom &b) -> Real;
auto AtomVdwEnergy(const amber::FFParm &parm, const Real square_distance, const size_t atom1,
                   const size_t atom2) -> Real;
} // namespace property

namespace statistics {
// 均值
template <typename T> auto Mean(tools::span<const T> data) -> Real {
    const Real sum = std::accumulate(data.begin(), data.end(), 0.0);
    return sum / data.size();
}
// 中位数
template <typename T> auto Median(tools::span<const T> data) -> Real {
    std::vector<T> data_(data.begin(), data.end());
    std::sort(data_.begin(), data_.end());
    const size_t n = data_.size();
    const size_t half = n / 2;
    if (n % 2 == 0) {
        return (ToReal(data_[half - 1]) + ToReal(data_[half])) / Real(2);
    } else {
        return ToReal(data_[n / 2]);
    }
}
// 任意分位数
template <typename T1, typename T2>
auto Percenty(tools::span<const T1> data, T2 percent) -> std::pair<Real, Real> {
    std::vector<T1> data_(data.begin(), data.end());
    std::sort(data_.begin(), data_.end());
    auto percentile = [&](Real p) -> Real {
        const Real pos = (data_.size() - 1) * p;
        const size_t idx = static_cast<size_t>(pos);
        const Real frac = pos - idx;

        if (idx + 1 < data_.size()) {
            return ToReal(data_[idx]) * (1 - frac) + ToReal(data_[idx + 1]) * frac;
        } else {
            return ToRead(data_[idx]);
        }
    };
    return percentile(ToReal(percent)), percentile(1 - ToReal(percent));
}
// 极差
template <typename T> auto Range(tools::span<const T> data) -> Real {
    auto minmax = std::minmax_element(data.begin(), data.end());
    return ToReal(*minmax.second) - ToReal(*minmax.first);
}
// 样本方差
template <typename T> auto SampleVariance(tools::span<const T> data) -> Real {
    const Real mean = Mean(data);
    Real accum = 0.0;
    for (auto d : data) { accum += tools::SquareOne(ToReal(d) - mean); }
    return accum / (data.size() - 1);
}
// 样本标准差
template <typename T> auto SampleStdVariance(tools::span<const T> data) -> Real {
    return std::sqrt(SampleVariance(data));
}
// 方差
template <typename T> auto Variance(tools::span<const T> data) -> Real {
    const Real mean = Mean(data);
    Real accum = 0.0;
    for (auto d : data) { accum += tools::SquareOne(ToReal(d) - mean); }
    return accum / data.size();
}
// 标准差
template <typename T> auto StdVariance(tools::span<const T> data) -> Real {
    return std::sqrt(Variance(data));
}
// 平均绝对误差
template <typename T1, typename T2>
auto MAE(tools::span<const T1> predict, tools::span<const T2> truth) -> Real {
    Real sum = 0.0;
    for (size_t i = 0; i < predict.size(); ++i) {
        sum += std::abs(ToReal(predict[i]) - ToReal(truth[i]));
    }
    return sum / ToReal(predict.size());
}
// 平均绝对百分误差
template <typename T1, typename T2>
auto MAPE(tools::span<const T1> predict, tools::span<const T2> truth) -> Real {
    Real sum = 0;
    for (size_t i = 0; i < predict.size(); i++) {
        if (truth[i] == 0) continue; // 避免除以零
        sum += std::abs((ToReal(predict[i]) - ToReal(truth[i])) / ToReal(truth[i]));
    }
    return (sum / ToReal(predict.size())) * Real(100); // 百分比
}
// 均方误差
template <typename T1, typename T2>
auto MSE(tools::span<const T1> predict, tools::span<const T2> truth) -> Real {
    Real sum = 0.0;
    for (size_t i = 0; i < predict.size(); ++i) {
        sum += SquareOne(ToReal(predict[i]) - ToReal(truth[i]));
    }
    return sum / ToReal(predict.size());
}
// 均方根误差
template <typename T1, typename T2>
auto RMSE(tools::span<const T1> predict, tools::span<const T2> truth) -> Real {
    return std::sqrt(MSE(predict, truth));
}
} // namespace statistics
#endif

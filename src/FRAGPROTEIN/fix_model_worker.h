#pragma once
#ifndef LMP_FIX_FRAGMLP_MODEL_WORKER
#define LMP_FIX_FRAGMLP_MODEL_WORKER

#include "fix_amino_struct.h"

#include <c10/core/DeviceGuard.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/cuda.h>
#include <torch/script.h>

#include <cstring>
#include <vector>

#include <condition_variable>
#include <future>
#include <mutex>
#include <thread>

struct TaskPackage {
  ModelInput *input;
  std::promise<ModelOutput> output_promise;

  TaskPackage(ModelInput *in, std::promise<ModelOutput> &&pr) :
      input(in), output_promise(std::move(pr))
  {
  }
};

class MLPManager {
 public:
  virtual void ProcessBatch(ModelInput *inputs, std::size_t length,
                            std::vector<ModelOutput> &out_results) = 0;
  virtual ~MLPManager() = default;
};

class Scheduler {
 public:
  struct Limit {
    int max_workers;           // 最大并发worker数，0表示无限制
    std::size_t max_weight;    // 最大并发权重，0表示无限制
  };

  Scheduler() : limit_{0, 0} {}
  Scheduler(Limit limit) : limit_(limit), current_workers_(0), current_weight_(0) {}

  // 移动构造函数
  Scheduler(Scheduler &&other) noexcept :
      limit_(other.limit_),
      current_workers_(other.current_workers_.load(std::memory_order_relaxed)),
      current_weight_(other.current_weight_.load(std::memory_order_relaxed))
  {
  }

  // 移动赋值运算符
  Scheduler &operator=(Scheduler &&other) noexcept
  {
    if (this != &other) {
      limit_ = other.limit_;
      current_workers_.store(other.current_workers_.load(std::memory_order_relaxed),
                             std::memory_order_relaxed);
      current_weight_.store(other.current_weight_.load(std::memory_order_relaxed),
                            std::memory_order_relaxed);
    }
    return *this;
  }

  Limit GetLimit() const { return limit_; }
  void SetLimit(Limit limit) { limit_ = limit; }
  int CurrentWorkers() const { return current_workers_; }
  std::size_t CurrentWeight() const { return current_weight_; }

  bool CanAcquire(std::size_t weight) const
  {
    // 快速预检查，非线程安全，仅用于预判
    if (limit_.max_workers > 0) {
      // 使用worker计数控制
      return current_workers_.load(std::memory_order_relaxed) < limit_.max_workers;
    } else if (limit_.max_weight > 0) {
      // 使用weight控制
      return current_weight_.load(std::memory_order_relaxed) + weight <= limit_.max_weight;
    }
    return true;    // 无限制
  }

  bool TryAcquire(std::size_t weight)
  {
    if (limit_.max_workers > 0) {
      int expected = current_workers_.load(std::memory_order_acquire);
      do {
        if (expected >= limit_.max_workers) return false;
      } while (!current_workers_.compare_exchange_weak(
          expected, expected + 1, std::memory_order_acq_rel, std::memory_order_acquire));

      current_weight_.fetch_add(weight, std::memory_order_relaxed);
      return true;
    } else if (limit_.max_weight > 0) {
      std::size_t expected_weight = current_weight_.load(std::memory_order_acquire);
      do {
        if (expected_weight + weight > limit_.max_weight) return false;
      } while (!current_weight_.compare_exchange_weak(expected_weight, expected_weight + weight,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_acquire));

      current_workers_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    current_workers_.fetch_add(1, std::memory_order_relaxed);
    current_weight_.fetch_add(weight, std::memory_order_relaxed);
    return true;
  }

  void Release(std::size_t weight)
  {
    if (limit_.max_workers > 0) {
      // worker模式：减少worker计数和权重
      current_workers_.fetch_sub(1, std::memory_order_release);
      current_weight_.fetch_sub(weight, std::memory_order_relaxed);
    } else if (limit_.max_weight > 0) {
      // 权重模式：减少权重计数和worker计数
      current_weight_.fetch_sub(weight, std::memory_order_release);
      current_workers_.fetch_sub(1, std::memory_order_relaxed);
    } else {
      // 无限制模式
      current_workers_.fetch_sub(1, std::memory_order_relaxed);
      current_weight_.fetch_sub(weight, std::memory_order_relaxed);
    }
  }

 private:
  Limit limit_;
  std::atomic<int> current_workers_{0};
  std::atomic<std::size_t> current_weight_{0};    // 原子类型
};

class ModelWorker {
 public:
  ModelWorker(int id, const std::string &model_path, torch::Device device, torch::ScalarType dtype,
              double efactor, double ffactor, int comp_size);

  ~ModelWorker();

  std::future<void> AcceptTasks(std::vector<TaskPackage> &tasks);

 private:
  int amino_type_;

  torch::Device device_;
  torch::ScalarType dtype_;
  torch::jit::script::Module module_;
  double cutoff_;
  double energy_factor_;
  double forces_factor_;
  int compute_size_;

  bool has_batch_promise_;
  std::promise<void> current_batch_done_promise_;
  std::vector<TaskPackage> incoming_queue_;    // 待交换桶
  std::vector<TaskPackage> active_queue_;      // 正在算桶

  std::mutex mtx_;
  std::condition_variable cv_;
  std::thread worker_thread_;
  bool stop_;

  auto PrepareInputDict(int batch_start, int batch_end) -> torch::Dict<std::string, torch::Tensor>;
  auto Run() -> void;
};

inline ModelWorker::ModelWorker(int id, const std::string &model_path, torch::Device device,
                                torch::ScalarType dtype, double efactor, double ffactor,
                                int comp_size) :
    amino_type_(id), device_(device), dtype_(dtype), stop_(false), energy_factor_(efactor),
    forces_factor_(ffactor), compute_size_(comp_size), has_batch_promise_(false)
{
  try {
    auto raw_module = torch::jit::load(model_path);
    cutoff_ = raw_module.attr("cutoff").toTensor().item<double>();

    torch::jit::GraphOptimizerEnabledGuard guard{true};
    torch::jit::setGraphExecutorOptimize(true);

    raw_module.to(device, dtype);
    raw_module.eval();
    module_ = torch::jit::optimize_for_inference(raw_module);

    // std::cout << "Worker " << id_ << " model: " << model_path << " loaded on " << device_ << ", cutoff = " << cutoff_ << std::endl;
  } catch (const c10::Error &e) {
    throw std::runtime_error("Error loading model: " + e.msg());
  }

  incoming_queue_.reserve(compute_size_);
  active_queue_.reserve(compute_size_);

  worker_thread_ = std::thread(&ModelWorker::Run, this);
}

inline ModelWorker::~ModelWorker()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = true;
  }
  cv_.notify_all();

  if (worker_thread_.joinable()) { worker_thread_.join(); }
  // std::cout << "ModelWorker thread " << id_ << " destructed." << std::endl;
}

inline std::future<void> ModelWorker::AcceptTasks(std::vector<TaskPackage> &tasks)
{
  std::promise<void> batch_finished_pr;
  auto fut = batch_finished_pr.get_future();
  {
    std::lock_guard<std::mutex> lock(mtx_);
    incoming_queue_.swap(tasks);
    // 将此批次的回执存入队列（或记录在成员变量中）
    current_batch_done_promise_ = std::move(batch_finished_pr);
    has_batch_promise_ = true;
  }
  cv_.notify_one();
  return fut;
}

inline auto ModelWorker::PrepareInputDict(int batch_start,
                                          int batch_end) -> torch::Dict<std::string, torch::Tensor>
{

  // 第一遍：计算总原子数和总邻居对数
  int64_t total_atoms = 0;
  int64_t total_pairs = 0;
  for (int b = batch_start; b < batch_end; ++b) {
    auto &msg = active_queue_[b].input;
    int64_t n = msg->n;
    total_atoms += n;

    // 计算距离矩阵以统计邻居对数
    auto coords_cpu = torch::from_blob(msg->positions.data(), {n, 3}, torch::kDouble);
    auto coords_device = coords_cpu.to(device_, dtype_);

    auto dist_matrix = torch::cdist(coords_device, coords_device, 2.0);    // L2距离
    auto dist_sq = dist_matrix * dist_matrix;                              // 平方距离

    auto cutoff_sq_tensor = torch::tensor(cutoff_ * cutoff_, torch::device(device_).dtype(dtype_));
    auto mask = dist_sq < cutoff_sq_tensor;

    // 排除对角线 (i == j)
    auto eye_mask = torch::eye(n, torch::device(device_).dtype(torch::kBool));
    mask = mask & ~eye_mask;

    total_pairs += mask.sum().item<int64_t>();
  }

  // 预分配最终张量
  auto coords_tensor = torch::empty({total_atoms, 3}, torch::device(device_).dtype(dtype_));
  auto numbers_tensor = torch::empty({total_atoms}, torch::device(device_).dtype(torch::kInt64));
  auto idxi_tensor = torch::empty({total_pairs}, torch::device(device_).dtype(torch::kInt64));
  auto idxj_tensor = torch::empty({total_pairs}, torch::device(device_).dtype(torch::kInt64));
  auto batch_tensor = torch::empty({total_atoms}, torch::device(device_).dtype(torch::kInt64));

  // 第二遍：填充数据
  int64_t atom_offset = 0;
  int64_t pair_offset = 0;
  int batch_local_index = 0;

  for (int b = batch_start; b < batch_end; ++b) {
    auto &msg = active_queue_[b].input;
    int64_t n = msg->n;

    // 坐标转换并填充
    auto coords_cpu = torch::from_blob(msg->positions.data(), {n, 3}, torch::kDouble);
    auto coords_device = coords_cpu.to(device_, dtype_);
    coords_tensor.slice(0, atom_offset, atom_offset + n).copy_(coords_device);

    // 原子序填充
    auto z = torch::from_blob(msg->species.data(), {n}, torch::kInt).to(device_, torch::kInt64);
    numbers_tensor.slice(0, atom_offset, atom_offset + n).copy_(z);

    // 邻居搜索
    auto dist_matrix = torch::cdist(coords_device, coords_device, 2.0);
    auto dist_sq = dist_matrix * dist_matrix;

    auto cutoff_sq_tensor = torch::tensor(cutoff_ * cutoff_, torch::device(device_).dtype(dtype_));
    auto mask = dist_sq < cutoff_sq_tensor;

    auto eye_mask = torch::eye(n, torch::device(device_).dtype(torch::kBool));
    mask = mask & ~eye_mask;

    auto indices = torch::nonzero(mask);    // 形状: [K, 2]

    if (indices.size(0) > 0) {
      auto idx_i = indices.select(1, 0) + atom_offset;
      auto idx_j = indices.select(1, 1) + atom_offset;

      // 直接拷贝到预分配张量的对应位置
      idxi_tensor.slice(0, pair_offset, pair_offset + indices.size(0)).copy_(idx_i);
      idxj_tensor.slice(0, pair_offset, pair_offset + indices.size(0)).copy_(idx_j);
    }

    // 批次ID填充
    batch_tensor.slice(0, atom_offset, atom_offset + n).fill_(batch_local_index);

    // 更新偏移量
    pair_offset += indices.size(0);
    atom_offset += n;
    batch_local_index++;
  }

  // 设置坐标张量需要梯度
  coords_tensor.set_requires_grad(true);

  // 构造输入 Dict
  torch::Dict<std::string, torch::Tensor> batch_data;
  batch_data.insert("coordinate", coords_tensor);
  batch_data.insert("atomic_number", numbers_tensor);
  batch_data.insert("idx_i", idxi_tensor);
  batch_data.insert("idx_j", idxj_tensor);
  batch_data.insert("ghost_neigh", idxj_tensor);    // 非周期性
  batch_data.insert("batch", batch_tensor);

  return batch_data;
}

inline auto ModelWorker::Run() -> void
{
  c10::DeviceGuard guard(device_);

  while (true) {
    // 快速交换数据
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait(lock, [this] {
        return !incoming_queue_.empty() or stop_;
      });

      if (stop_ and incoming_queue_.empty()) {
        // std::cout << "Worker thread " << id_ << " exiting loop." << std::endl;
        break;
      }
      active_queue_.swap(incoming_queue_);
    }

    if (!active_queue_.empty()) {
      int total_tasks = active_queue_.size();
      int processed = 0;

      // 分批处理循环
      while (processed < total_tasks) {
        // 确定当前批次大小
        int batch_end = std::min(processed + compute_size_, total_tasks);
        int batch_size = batch_end - processed;

        // 准备当前批次的输入数据
        auto batch_data = PrepareInputDict(processed, batch_end);

        // 推理
        std::vector<std::string> props_vec = {"energy", "forces"};
        auto props = c10::List<std::string>(props_vec);
        auto result = module_.forward({batch_data, props, false}).toGenericDict();

        auto energy = result.at("energy_p").toTensor();
        auto forces = result.at("forces_p").toTensor();

        energy = energy * energy_factor_;
        forces = forces * forces_factor_;

        auto energy_out = energy.to(torch::kCPU, torch::kFloat64).contiguous();
        auto forces_out = forces.to(torch::kCPU, torch::kFloat64).contiguous();

        // 处理当前批次的结果
        int64_t atom_cursor = 0;
        for (int b = processed; b < batch_end; ++b) {
          ModelOutput res;
          res.n = active_queue_[b].input->n;
          res.energy = energy_out[b - processed].item<double>();
          res.forces.reserve(res.n);

          // 切片获取该数据的力
          auto f_slice = forces_out.narrow(0, atom_cursor, res.n);
          res.forces.assign(static_cast<double *>(f_slice.data_ptr()),
                            static_cast<double *>(f_slice.data_ptr()) + res.n * 3);

          auto prom = std::move(active_queue_[b].output_promise);
          try {
            prom.set_value(std::move(res));
          } catch (const std::future_error &e) {
            throw std::runtime_error("Worker " + std::to_string(amino_type_) +
                                     ": Failed to set promise for task " + std::to_string(b));
          }
          atom_cursor += res.n;
        }

        // 更新处理进度
        processed = batch_end;
      }

      {
        std::lock_guard<std::mutex> lock(mtx_);
        if (has_batch_promise_) {
          current_batch_done_promise_.set_value();
          has_batch_promise_ = false;
        }
      }

      active_queue_.clear();
    } else {
      // 队列为空，但仍有批次承诺需要完成
      std::lock_guard<std::mutex> lock(mtx_);
      if (has_batch_promise_) {
        current_batch_done_promise_.set_value();
        has_batch_promise_ = false;
      }
    }
  }
}

struct PinnedBuffer {
  torch::Device device;
  torch::ScalarType dtype;
  int64_t max_atoms;    // 预分配的最大原子数

  // 固定内存（CPU pinned）
  torch::Tensor pinned_coords;     // 形状: [max_atoms, 3], 类型: torch::kFloat64
  torch::Tensor pinned_numbers;    // 形状: [max_atoms], 类型: torch::kInt32
  torch::Tensor pinned_batch;

  // 设备内存（GPU）
  torch::Tensor device_coords;     // 形状: [max_atoms, 3], 类型: dtype
  torch::Tensor device_numbers;    // 形状: [max_atoms], 类型: torch::kInt64
  torch::Tensor device_batch;

  PinnedBuffer(torch::Device dev, torch::ScalarType dt, int64_t max_batch,
               int64_t max_atoms_per_struc = 150) :
      device(dev), dtype(dt), max_atoms(max_batch * max_atoms_per_struc)
  {
    auto pinned_opts = torch::TensorOptions().device(torch::kCPU).pinned_memory(true);
    auto pinned_int_opts =
        torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt64).pinned_memory(true);

    auto gpu_opts = torch::TensorOptions().device(device).dtype(dtype);
    auto gpu_int_opts = torch::TensorOptions().device(device).dtype(torch::kInt64);

    // 注意：如果是双精度输入，coords 必须是 kFloat64
    pinned_coords = torch::empty({max_atoms, 3}, pinned_opts.dtype(torch::kFloat64));
    pinned_numbers = torch::empty({max_atoms}, pinned_int_opts);
    pinned_batch = torch::empty({max_atoms}, pinned_int_opts);

    device_coords = torch::empty({max_atoms, 3}, gpu_opts);
    device_numbers = torch::empty({max_atoms}, gpu_int_opts);
    device_batch = torch::empty({max_atoms}, gpu_int_opts);
  }

  void copy_data(const ModelInput *msg, int batch_idx, int64_t offset)
  {
    int64_t n = msg->n;
    // 拷贝坐标 (严格使用 msg->n)
    std::memcpy(pinned_coords.data_ptr<double>() + offset * 3, msg->positions.data(),
                n * 3 * sizeof(double));

    // 拷贝并转换原子序
    int64_t *num_ptr = pinned_numbers.data_ptr<int64_t>() + offset;
    for (int i = 0; i < n; ++i) num_ptr[i] = static_cast<int64_t>(msg->species[i]);

    // 填充 batch 归属
    int64_t *batch_ptr = pinned_batch.data_ptr<int64_t>() + offset;
    std::fill(batch_ptr, batch_ptr + n, batch_idx);
  }

  void async_transfer(int64_t total_atoms)
  {
    // PyTorch的 copy_ 如果传入 non_blocking=true 且 source 是 pinned 的，会自动异步转换并拷贝
    device_coords.slice(0, 0, total_atoms).copy_(pinned_coords.slice(0, 0, total_atoms), true);
    device_numbers.slice(0, 0, total_atoms).copy_(pinned_numbers.slice(0, 0, total_atoms), true);
    device_batch.slice(0, 0, total_atoms).copy_(pinned_batch.slice(0, 0, total_atoms), true);
  }
};

class PinnedModelWorker {
 public:
  PinnedModelWorker(int id, const std::string &model_path, torch::Device device,
                    torch::ScalarType dtype, double efactor, double ffactor, int comp_size);

  ~PinnedModelWorker();

  std::future<void> AcceptTasks(std::vector<TaskPackage> &tasks);

 private:
  int amino_type_;

  torch::Device device_;
  torch::ScalarType dtype_;
  std::optional<c10::cuda::CUDAStream> stream_;
  torch::jit::script::Module module_;
  double cutoff_;
  double energy_factor_;
  double forces_factor_;
  int compute_size_;

  bool has_batch_promise_;
  std::promise<void> current_batch_done_promise_;
  std::vector<TaskPackage> incoming_queue_;    // 待交换桶
  std::vector<TaskPackage> active_queue_;      // 正在算桶

  std::mutex mtx_;
  std::condition_variable cv_;
  std::thread worker_thread_;
  bool stop_;

  // 固定内存缓冲区
  PinnedBuffer buffer_;

  auto PrepareInputDict(int batch_start, int batch_end) -> torch::Dict<std::string, torch::Tensor>;
  auto Run() -> void;
};

inline PinnedModelWorker::PinnedModelWorker(int id, const std::string &model_path,
                                            torch::Device device, torch::ScalarType dtype,
                                            double efactor, double ffactor, int comp_size) :
    amino_type_(id), device_(device), dtype_(dtype), stop_(false), energy_factor_(efactor),
    forces_factor_(ffactor), compute_size_(comp_size), has_batch_promise_(false),
    buffer_(device, dtype, comp_size, FIXED_ATOM_COUNTS[id]), stream_(std::nullopt)
{
  try {
    auto raw_module = torch::jit::load(model_path);
    cutoff_ = raw_module.attr("cutoff").toTensor().item<double>();

    torch::jit::GraphOptimizerEnabledGuard guard{true};
    torch::jit::setGraphExecutorOptimize(true);

    raw_module.to(device, dtype);
    raw_module.eval();
    module_ = torch::jit::optimize_for_inference(raw_module);

    // std::cout << "Worker " << id_ << " model: " << model_path << " loaded on " << device_ << ", cutoff = " << cutoff_ << std::endl;
  } catch (const c10::Error &e) {
    throw std::runtime_error("Error loading model: " + e.msg());
  }

  incoming_queue_.reserve(compute_size_);
  active_queue_.reserve(compute_size_);

  worker_thread_ = std::thread(&PinnedModelWorker::Run, this);
}

inline PinnedModelWorker::~PinnedModelWorker()
{
  {
    std::lock_guard<std::mutex> lock(mtx_);
    stop_ = true;
  }
  cv_.notify_all();

  if (worker_thread_.joinable()) { worker_thread_.join(); }
  // std::cout << "PinnedModelWorker thread " << id_ << " destructed." << std::endl;
}

inline std::future<void> PinnedModelWorker::AcceptTasks(std::vector<TaskPackage> &tasks)
{
  std::promise<void> batch_finished_pr;
  auto fut = batch_finished_pr.get_future();
  {
    std::lock_guard<std::mutex> lock(mtx_);
    incoming_queue_.swap(tasks);
    current_batch_done_promise_ = std::move(batch_finished_pr);
    has_batch_promise_ = true;
  }
  cv_.notify_one();
  return fut;
}

inline auto PinnedModelWorker::PrepareInputDict(int batch_start, int batch_end)
    -> torch::Dict<std::string, torch::Tensor>
{
  const int batch_size = batch_end - batch_start;

  int64_t total_atoms = 0;
  for (int b = batch_start; b < batch_end; ++b) {
    auto &msg = active_queue_[b].input;
    buffer_.copy_data(msg, b - batch_start, total_atoms);
    total_atoms += msg->n;
  }

  // DMA异步拷贝
  buffer_.async_transfer(total_atoms);

  auto coords = buffer_.device_coords.slice(0, 0, total_atoms);
  auto numbers = buffer_.device_numbers.slice(0, 0, total_atoms);
  auto batch = buffer_.device_batch.slice(0, 0, total_atoms);

  auto diff = coords.unsqueeze(1) - coords.unsqueeze(0);
  auto rsq = diff.pow_(2).sum(-1);
  auto cutoff_sq = torch::full({}, cutoff_ * cutoff_, coords.options());

  auto same_frag_mask = (batch.unsqueeze(1) == batch.unsqueeze(0));
  auto eye_mask = torch::eye(total_atoms, coords.options().dtype(torch::kBool));
  auto mask = (rsq < cutoff_sq) & same_frag_mask & (~eye_mask);

  auto indices = mask.nonzero();
  auto idxi_tensor = indices.select(1, 0).contiguous();
  auto idxj_tensor = indices.select(1, 1).contiguous();

  coords.set_requires_grad(true);

  torch::Dict<std::string, torch::Tensor> batch_data;
  batch_data.insert("coordinate", coords);
  batch_data.insert("atomic_number", numbers);
  batch_data.insert("idx_i", idxi_tensor);
  batch_data.insert("idx_j", idxj_tensor);
  batch_data.insert("ghost_neigh", idxj_tensor);
  batch_data.insert("batch", batch);

  return batch_data;
}

inline auto PinnedModelWorker::Run() -> void
{
  c10::DeviceGuard dev_guard(device_);
  // c10::cuda::OptionalCUDAStreamGuard stream_guard(stream_);

  while (true) {
    // 快速交换数据
    {
      std::unique_lock<std::mutex> lock(mtx_);
      cv_.wait(lock, [this] {
        return !incoming_queue_.empty() or stop_;
      });

      if (stop_ and incoming_queue_.empty()) {
        // std::cout << "Worker thread " << id_ << " exiting loop." << std::endl;
        break;
      }
      active_queue_.swap(incoming_queue_);
    }

    if (!active_queue_.empty()) {
      int total_tasks = active_queue_.size();
      int processed = 0;

      // 分批处理循环
      while (processed < total_tasks) {
        // 确定当前批次大小
        int batch_end = std::min(processed + compute_size_, total_tasks);
        int batch_size = batch_end - processed;

        auto batch_data = PrepareInputDict(processed, batch_end);

        std::vector<std::string> props_vec = {"energy", "forces"};
        auto props = c10::List<std::string>(props_vec);
        auto result = module_.forward({batch_data, props, false}).toGenericDict();

        auto energy = result.at("energy_p").toTensor();
        auto forces = result.at("forces_p").toTensor();

        energy = energy * energy_factor_;
        forces = forces * forces_factor_;

        auto energy_out = energy.to(torch::kCPU, torch::kFloat64).contiguous();
        auto forces_out = forces.to(torch::kCPU, torch::kFloat64).contiguous();

        int64_t atom_cursor = 0;
        for (int b = processed; b < batch_end; ++b) {
          ModelOutput res;
          res.n = active_queue_[b].input->n;
          res.energy = energy_out[b - processed].item<double>();
          res.forces.reserve(res.n);

          auto f_slice = forces_out.narrow(0, atom_cursor, res.n);
          res.forces.assign(static_cast<double *>(f_slice.data_ptr()),
                            static_cast<double *>(f_slice.data_ptr()) + res.n * 3);

          auto prom = std::move(active_queue_[b].output_promise);
          try {
            prom.set_value(std::move(res));
          } catch (const std::future_error &e) {
            throw std::runtime_error("Worker " + std::to_string(amino_type_) +
                                     ": Failed to set promise for task " + std::to_string(b));
          }
          atom_cursor += res.n;
        }

        processed = batch_end;
      }

      {
        std::lock_guard<std::mutex> lock(mtx_);
        if (has_batch_promise_) {
          current_batch_done_promise_.set_value();
          has_batch_promise_ = false;
        }
      }

      active_queue_.clear();
    } else {
      std::lock_guard<std::mutex> lock(mtx_);
      if (has_batch_promise_) {
        current_batch_done_promise_.set_value();
        has_batch_promise_ = false;
      }
    }
  }
}

#endif

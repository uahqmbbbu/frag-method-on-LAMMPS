#pragma once
#ifndef LMP_FIX_FRAGMLP_MODEL_MANAGER_OLD
#define LMP_FIX_FRAGMLP_MODEL_MANAGER_OLD

#include "fix_amino_struct.h"
#include "fix_model_worker.h"

#include <c10/core/DeviceGuard.h>
#include <torch/cuda.h>

#include <iostream>
#include <unordered_map>
#include <vector>

#include <future>
#include <memory>
#include <mutex>

// 旧版并发调度器：管理资源限制（worker数量和权重），支持贪心选择（非线程安全）
class OldScheduler {
 public:
  struct Limit {
    int max_workers;           // 最大并发worker数，0表示无限制
    std::size_t max_weight;    // 最大并发权重，0表示无限制
  };

  OldScheduler(Limit limit) : limit_(limit), current_workers_(0), current_weight_(0) {}

  // 尝试占用资源，如果成功则返回true并更新内部计数
  auto TryAcquire(std::size_t weight) -> bool
  {
    if (limit_.max_workers > 0 && current_workers_ + 1 > limit_.max_workers) { return false; }
    if (limit_.max_weight > 0 && current_weight_ + weight > limit_.max_weight) { return false; }
    ++current_workers_;
    current_weight_ += weight;
    return true;
  }

  // 释放资源
  auto Release(std::size_t weight) -> void
  {
    --current_workers_;
    current_weight_ -= weight;
  }

  // 获取当前已用资源
  auto CurrentWorkers() const { return current_workers_; }
  auto CurrentWeight() const { return current_weight_; }

  // 检查是否可以占用指定权重的资源（不实际占用）
  auto CanAcquire(std::size_t weight) const -> bool
  {
    if (limit_.max_workers > 0 && current_workers_ + 1 > limit_.max_workers) { return false; }
    if (limit_.max_weight > 0 && current_weight_ + weight > limit_.max_weight) { return false; }
    return true;
  }

  // 获取限制配置
  Limit GetLimit() const { return limit_; }

 private:
  Limit limit_;
  int current_workers_;
  std::size_t current_weight_;
};

// 旧版模型管理器：负责接收TaskManager分配的任务，转交任务数据给ModelWorker
class OldModelManager : public MLPManager {
 public:
  OldModelManager(int device_id, const std::string &model_prefix, torch::ScalarType dtype);
  ~OldModelManager() override;

  // MLPManager接口实现
  void ProcessBatch(ModelInput *inputs, std::size_t length,
                    std::vector<ModelOutput> &out_results) override;

 private:
  int device_id_;
  torch::ScalarType dtype_;
  std::string model_prefix_;
  const int default_batch_size_ = 64;
  const int default_max_workers_gpu_ = 8;
  const int default_max_workers_cpu_ = 1;
  const int default_max_weight_ = 1000;

  // Worker管理
  std::vector<std::unique_ptr<ModelWorker>> amino_workers_;    // 按氨基酸类型存储
  std::vector<ModelWorker *> inputs_to_workers_;               // 输入索引 -> worker指针

  std::vector<TaskPackage> dispatcher_bins_[static_cast<int>(Amino::COUNT)];

  // 用于收集结果的futures
  std::vector<std::future<ModelOutput>> result_futures_;

  // 配置管理
  int batch_size_;                // 批处理大小（从环境变量读取）
  int max_concurrent_workers_;    // 最大并发worker数
  int max_concurrent_weight_;    // 最大并发权重阈值（从环境变量FRAG_MAX_WEIGHT读取）

  // 任务跟踪
  mutable std::mutex mutex_;
  std::unordered_map<int, int> active_task_counts_;    // 氨基酸类型 -> 活动任务数

  // 辅助方法
  std::unique_ptr<ModelWorker> CreateModelWorker(int amino_type, torch::Device device);
  bool IsCUDADevice() const { return device_id_ >= 0; }

  // 负载计算
  auto CalculateWeight(int amino_type, int task_count) const -> std::size_t;

  // 旧版接口方法
  auto SubmitInputs(ModelInput *inputs, std::size_t length) -> void;
  auto StartProcessing() -> void;
  auto WaitForCompletion() -> std::vector<ModelOutput>;
};

inline OldModelManager::OldModelManager(int device_id, const std::string &model_prefix,
                                        torch::ScalarType dtype) :
    device_id_(device_id), model_prefix_(model_prefix), dtype_(dtype)
{
  // 1. 读取批处理大小配置（环境变量）
  const char *batch_size_env = std::getenv("FRAG_BATCH_SIZE");
  if (batch_size_env) {
    int env_batch_size = std::atoi(batch_size_env);
    if (env_batch_size > 0) {
      batch_size_ = env_batch_size;
      // std::cout << "ModelManager: Using batch size from environment: " << batch_size_ << std::endl;
    } else {
      batch_size_ = default_batch_size_;
      throw std::runtime_error(
          "Warning: Invalid FRAG_BATCH_SIZE value: " + std::string(batch_size_env) +
          ", using default: " + std::to_string(batch_size_));
    }
  } else {
    batch_size_ = default_batch_size_;
  }
  // 限制batch size范围
  batch_size_ = std::max(1, batch_size_);
  batch_size_ = std::min(1024, batch_size_);    // 最大1024

  // 2. 设置最大并发worker数
  const char *max_workers_env = std::getenv("FRAG_MAX_WORKER");
  if (max_workers_env) {
    int env_max_workers = std::atoi(max_workers_env);
    if (env_max_workers > 0) {
      max_concurrent_workers_ = env_max_workers;
      // std::cout << "ModelManager: Using max concurrent workers from " "environment: " << max_concurrent_workers_ << std::endl;
    } else {
      // 环境变量值无效，回退到设备默认值
      if (IsCUDADevice()) {
        max_concurrent_workers_ = default_max_workers_gpu_;
      } else {
        max_concurrent_workers_ = default_max_workers_cpu_;
      }
      std::cerr << "Warning: Invalid FRAG_MAX_WORKER value: " << max_workers_env
                << ", using default: " << max_concurrent_workers_ << std::endl;
    }
  } else {
    // 环境变量未设置，使用设备默认值
    if (IsCUDADevice()) {
      max_concurrent_workers_ = default_max_workers_gpu_;
    } else {
      max_concurrent_workers_ = default_max_workers_cpu_;
    }
  }

  // 3. 设置最大并发权重阈值（从环境变量FRAG_MAX_WEIGHT读取）
  const char *max_weight_env = std::getenv("FRAG_MAX_WEIGHT");
  if (max_weight_env) {
    int env_weight = std::atoi(max_weight_env);
    if (env_weight > 0) {
      max_concurrent_weight_ = env_weight;
      // std::cout << "ModelManager: Using max concurrent weight from " "environment: " << max_concurrent_weight_ << std::endl;
    } else {
      max_concurrent_weight_ = 0;    // 0表示禁用权重限制
      std::cerr << "Warning: Invalid FRAG_MAX_WEIGHT value: " << max_weight_env
                << ", disabling weight limit." << std::endl;
    }
  } else {
    max_concurrent_weight_ = 0;    // 默认禁用权重限制
  }

  // 初始化模型
  // enable the optimize of torch.script
  torch::jit::GraphOptimizerEnabledGuard guard{true};
  torch::jit::setGraphExecutorOptimize(true);

  // std::cout << "Initializing models for device " << device_id_ << "...\n" << std::flush;

  // 创建设备对象
  torch::Device device = torch::kCPU;
  device = (device_id_ >= 0) ? torch::Device(torch::kCUDA, device_id_) : torch::Device(torch::kCPU);

  std::unique_ptr<c10::DeviceGuard> device_guard;
  if (device.is_cuda()) {
    // 只要传入 device 对象，它就会自动切换到对应的 CUDA 设备
    device_guard = std::make_unique<c10::DeviceGuard>(device);
  }

  // 预分配amino_workers_空间
  amino_workers_.clear();
  amino_workers_.resize(static_cast<int>(Amino::COUNT));

  for (int i = 0; i < static_cast<int>(Amino::COUNT); ++i) {
    auto worker = CreateModelWorker(i, device);
    if (worker) {
      amino_workers_[i] = std::move(worker);
      active_task_counts_[i] = 0;
    }
  }
}

inline OldModelManager::~OldModelManager()
{
  // std::cout << "ModelManager for device " << device_id_ << " destructing..." << std::endl;
  amino_workers_.clear();
}

inline auto OldModelManager::CreateModelWorker(int amino_type,
                                               torch::Device device) -> std::unique_ptr<ModelWorker>
{
  try {
    // 构建模型路径
    std::string model_path = model_prefix_ + AMINONAMES[amino_type] + ".pt";

    return std::make_unique<ModelWorker>(amino_type,    // 使用氨基酸类型作为worker ID
                                         model_path, device, dtype_,
                                         ModelFactors[amino_type][0],    // energy factor
                                         ModelFactors[amino_type][1],    // force factor
                                         batch_size_    // 使用集中配置的batch size
    );
  } catch (const std::exception &e) {
    throw std::runtime_error("Failed to create ModelWorker for amino type " +
                             AMINONAMES[amino_type] + " on device " + std::to_string(device_id_) +
                             ": " + e.what());
  }
}

inline auto OldModelManager::CalculateWeight(int amino_type, int task_count) const -> std::size_t
{
  // 使用全局固定原子数数组
  static const auto &fixed_counts = FIXED_ATOM_COUNTS;
  if (amino_type >= 0 && amino_type < static_cast<int>(fixed_counts.size())) {
    return static_cast<std::size_t>(fixed_counts[amino_type]) * task_count;
  }
  return task_count;    // 回退到任务数
}

inline auto OldModelManager::SubmitInputs(ModelInput *inputs, std::size_t length) -> void
{
  for (auto &bin : dispatcher_bins_) { bin.clear(); }
  result_futures_.clear();
  result_futures_.reserve(length);

  for (std::size_t i = 0; i < length; ++i) {
    int amino_type = static_cast<int>(inputs[i].amino_type);

    // 创建promise/future对
    std::promise<ModelOutput> promise;
    std::future<ModelOutput> future = promise.get_future();

    // 存储future用于后续收集结果
    result_futures_.push_back(std::move(future));

    // 将输入和promise放入分发篮子
    dispatcher_bins_[amino_type].emplace_back(&inputs[i], std::move(promise));
  }
}

inline auto OldModelManager::StartProcessing() -> void
{
  // 1. 收集有任务的worker及其权重（任务数 × 固定原子数）
  std::vector<std::pair<int, std::size_t>> worker_weights;    // <amino_type, weight>
  for (int i = 0; i < static_cast<int>(Amino::COUNT); ++i) {
    if (!dispatcher_bins_[i].empty() && amino_workers_[i]) {
      std::size_t weight = CalculateWeight(i, dispatcher_bins_[i].size());
      worker_weights.emplace_back(i, weight);
    }
  }

  // 如果没有任务，直接返回
  if (worker_weights.empty()) { return; }

  // 2. 按权重排序（小任务优先）
  std::sort(worker_weights.begin(), worker_weights.end(), [](const auto &a, const auto &b) {
    return a.second < b.second;    // 按权重升序排序
  });

  // 3. 判断是否需要并发控制
  bool need_async_control = false;
  if (worker_weights.size() <= 1) {
    need_async_control = false;
  } else {
    if (max_concurrent_weight_ > 0) {
      // 使用权重限制：计算总权重
      std::size_t total_weight = 0;
      for (const auto &[amino_type, weight] : worker_weights) { total_weight += weight; }
      need_async_control = total_weight > max_concurrent_weight_;
    } else {
      // 使用worker数量限制
      need_async_control = max_concurrent_workers_ < worker_weights.size();
    }
  }

  if (!need_async_control) {
    // 同步启动所有worker
    for (const auto &[amino_type, weight] : worker_weights) {
      // 更新任务计数
      {
        std::lock_guard<std::mutex> lock(mutex_);
        active_task_counts_[amino_type] += dispatcher_bins_[amino_type].size();
      }

      // 将任务包交给worker
      amino_workers_[amino_type]->AcceptTasks(dispatcher_bins_[amino_type]);
    }
  } else {
    // 异步并发控制 - 使用调度器统一管理资源限制
    OldScheduler::Limit limit;
    if (max_concurrent_weight_ > 0) {
      limit.max_weight = max_concurrent_weight_;
      limit.max_workers = 0;    // 权重限制模式下，不限制worker数量
    } else {
      limit.max_workers = max_concurrent_workers_;
      limit.max_weight = 0;    // worker数量限制模式下，不限制权重
    }
    OldScheduler scheduler(limit);

    std::vector<std::pair<std::future<void>, std::size_t>> worker_futures;

    for (const auto &[amino_type, weight] : worker_weights) {
      // 复制到局部变量以避免结构化绑定捕获问题
      int at = amino_type;
      std::size_t w = weight;

      // 看是否可以占用定量的资源，否即检查已完成的任务并释放资源，直到可以占用为止
      while (!scheduler.CanAcquire(w)) {
        worker_futures.erase(std::remove_if(worker_futures.begin(), worker_futures.end(),
                                            [&scheduler](auto &pair) {
                                              auto &future = pair.first;
                                              auto w = pair.second;
                                              if (future.wait_for(std::chrono::seconds(0)) ==
                                                  std::future_status::ready) {
                                                scheduler.Release(w);
                                                return true;
                                              }
                                              return false;
                                            }),
                             worker_futures.end());
        if (!scheduler.CanAcquire(w)) {
          std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
      }
      scheduler.TryAcquire(w);

      auto future = std::async(std::launch::async, [this, at, w, &scheduler]() {
        {
          std::lock_guard<std::mutex> lock(mutex_);
          active_task_counts_[at] += dispatcher_bins_[at].size();
        }

        amino_workers_[at]->AcceptTasks(dispatcher_bins_[at]);
      });
      worker_futures.emplace_back(std::move(future), w);
    }

    for (auto &[future, weight] : worker_futures) { future.wait(); }
  }
}

inline auto OldModelManager::WaitForCompletion() -> std::vector<ModelOutput>
{
  // 阻塞式顺次收集结果，确保顺序与输入一致
  std::vector<ModelOutput> results;
  results.reserve(result_futures_.size());

  for (auto &future : result_futures_) {
    try {
      results.push_back(future.get());
    } catch (const std::exception &e) {
      throw std::runtime_error("Error getting task result: " + std::string(e.what()));
      // 返回空结果
      ModelOutput empty_result;
      empty_result.n = 0;
      empty_result.energy = 0.0;
      results.push_back(std::move(empty_result));
    }
  }

  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int i = 0; i < static_cast<int>(Amino::COUNT); ++i) {
      if (!dispatcher_bins_[i].empty()) { active_task_counts_[i] -= dispatcher_bins_[i].size(); }
    }
  }

  for (auto &bin : dispatcher_bins_) { bin.clear(); }
  result_futures_.clear();

  return results;
}

inline void OldModelManager::ProcessBatch(ModelInput *inputs, std::size_t length,
                                          std::vector<ModelOutput> &out_results)
{
  if (length == 0) { return; }

  // 使用旧版接口处理任务
  SubmitInputs(inputs, length);
  StartProcessing();
  std::vector<ModelOutput> results = WaitForCompletion();

  // 将结果复制到输出向量
  out_results.clear();
  out_results.reserve(length);
  for (auto &result : results) { out_results.push_back(std::move(result)); }
}
#endif    // LMP_FIX_FRAGMLP_MODEL_MANAGER_OLD

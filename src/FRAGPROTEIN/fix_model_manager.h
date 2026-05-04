#pragma once
#ifndef LMP_FIX_FRAGMLP_MODEL_MANAGER
#define LMP_FIX_FRAGMLP_MODEL_MANAGER

#include "fix_amino_struct.h"
#include "fix_model_worker.h"

#include <iostream>
#include <vector>

#include <future>
#include <memory>
#include <mutex>

class ModelManager : public MLPManager {
 public:
  ModelManager(int device_id, const std::string &model_prefix, torch::ScalarType dtype);
  ~ModelManager() override { amino_workers_.clear(); }

  void ProcessBatch(ModelInput *inputs, std::size_t length,
                    std::vector<ModelOutput> &out_results) override;

 private:
  int device_id_;
  std::string model_prefix_;
  torch::ScalarType dtype_;
  const int default_batch_size_ = 64;
  const int default_max_workers_gpu_ = 8;
  const int default_max_workers_cpu_ = 1;
  const int default_max_weight_ = 1000;
  int batch_size_;                // 批处理大小（从环境变量读取）
  int max_concurrent_workers_;    // 最大并发worker数
  int max_concurrent_weight_;    // 最大并发权重阈值（从环境变量FRAG_MAX_WEIGHT读取）

  void ReadEnv();
  void InitializeModels();
  void InitializeContainer();
  void InitializeScheduler();

  bool IsCUDADevice() const { return device_id_ >= 0; }
  std::size_t CalculateWeight(int amino_type, int task_count) const;
  void CleanupFinishedTasks();

  std::vector<std::unique_ptr<PinnedModelWorker>> amino_workers_;    // 按氨基酸类型存储

  Scheduler scheduler_;
  std::unique_ptr<std::mutex> mutex_;
  std::vector<std::pair<std::future<void>, std::size_t>> worker_futures_;
  std::vector<std::pair<int, std::size_t>> worker_weights_;

  std::vector<std::vector<TaskPackage>> dispatch_queues_;
  std::vector<std::future<ModelOutput>> result_futures_;
};

inline ModelManager::ModelManager(int device_id, const std::string &model_prefix,
                                  torch::ScalarType dtype) :
    device_id_(device_id), model_prefix_(model_prefix), dtype_(dtype)
{
  ReadEnv();
  InitializeModels();
  InitializeScheduler();
  InitializeContainer();
}

inline void ModelManager::ReadEnv()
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
  // std::cout << "ModelManager created for device " << device_id_ << " (batch size: " << batch_size_ << ", max concurrent workers: " << max_concurrent_workers_ << ", max concurrent weight: " << max_concurrent_weight_ << ")" << std::endl;
}

inline void ModelManager::InitializeModels()
{
  // enable the optimize of torch.script
  torch::jit::GraphOptimizerEnabledGuard guard{true};
  torch::jit::setGraphExecutorOptimize(true);

  // std::cout << "Initializing models for device " << device_id_ << "...\n" << std::flush;

  // 创建设备对象
  torch::Device device = (device_id_ >= 0) ? torch::Device(torch::kCUDA, device_id_)
                                           : torch::Device(torch::kCPU);

  std::unique_ptr<c10::DeviceGuard> device_guard;
  if (device.is_cuda()) {
    // 只要传入 device 对象，它就会自动切换到对应的 CUDA 设备
    device_guard = std::make_unique<c10::DeviceGuard>(device);
  }

  // 预分配amino_workers_空间
  amino_workers_.clear();
  amino_workers_.reserve(static_cast<int>(Amino::COUNT));

  for (int i = 0; i < static_cast<int>(Amino::COUNT); ++i) {
    try {
      std::string model_path = model_prefix_ + AMINONAMES[i] + ".pt";

      amino_workers_.emplace_back(
          std::make_unique<PinnedModelWorker>(i,    // 使用氨基酸类型作为worker ID
                                              model_path, device, dtype_,
                                              ModelFactors[i][0],    // energy factor
                                              ModelFactors[i][1],    // force factor
                                              batch_size_    // 使用集中配置的batch size
                                              ));
    } catch (const std::exception &e) {
      throw std::runtime_error("Failed to create ModelWorker for amino type " + AMINONAMES[i] +
                               " on device " + std::to_string(device_id_) + ": " + e.what());
    }
  }
}

inline void ModelManager::InitializeScheduler()
{
  Scheduler::Limit limit;
  if (max_concurrent_weight_ > 0) {
    limit.max_weight = max_concurrent_weight_;
    limit.max_workers = 0;
  } else {
    limit.max_workers = max_concurrent_workers_;
    limit.max_weight = 0;
  }
  scheduler_.SetLimit(limit);
  mutex_.reset(new std::mutex());
  worker_futures_.clear();
  worker_weights_.clear();
}

inline void ModelManager::InitializeContainer()
{
  dispatch_queues_.clear();
  dispatch_queues_.resize(static_cast<int>(Amino::COUNT));
  for (int a = 0; a < static_cast<int>(Amino::COUNT); ++a) { dispatch_queues_[a].reserve(2048); }

  result_futures_.clear();
}

inline auto ModelManager::CalculateWeight(int amino_type, int task_count) const -> std::size_t
{
  // 使用全局固定原子数数组
  static const auto &fixed_counts = FIXED_ATOM_COUNTS;
  if (amino_type >= 0 && amino_type < static_cast<int>(fixed_counts.size())) {
    std::size_t raw_weight = static_cast<std::size_t>(fixed_counts[amino_type]) * task_count;
    std::size_t max_per_type = static_cast<std::size_t>(fixed_counts[amino_type]) * batch_size_;
    return std::min(raw_weight, max_per_type);
  }
  return task_count;    // 回退到任务数
}

inline void ModelManager::CleanupFinishedTasks()
{
  std::lock_guard<std::mutex> lock(*mutex_);    // 保护 worker_futures_
  auto it = worker_futures_.begin();
  while (it != worker_futures_.end()) {
    if (it->first.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
      scheduler_.Release(it->second);    // 释放资源
      it = worker_futures_.erase(it);
    } else {
      ++it;
    }
  }
}

inline void ModelManager::ProcessBatch(ModelInput *inputs, std::size_t length,
                                       std::vector<ModelOutput> &out_results)
{
  if (length == 0) { return; }

  // 保存原始Limit，计算动态Limit
  Scheduler::Limit original_limit = scheduler_.GetLimit();
  Scheduler::Limit dynamic_limit;

  if (max_concurrent_weight_ > 0) {
    // 权重模式：动态调整权重上限
    dynamic_limit.max_weight =
        std::max(static_cast<std::size_t>(MAX_TYPE_ATOM * batch_size_), original_limit.max_weight);
    dynamic_limit.max_workers = 0;
  } else {
    // worker模式：保持worker数量限制
    dynamic_limit.max_workers = max_concurrent_workers_;
    dynamic_limit.max_weight = 0;
  }

  // 在主线程设置动态Limit（在异步分发之前）
  scheduler_.SetLimit(dynamic_limit);

  try {
    // 1. 快速分类和创建promise-future对（主线程）
    for (auto &bin : dispatch_queues_) { bin.clear(); }
    result_futures_.clear();
    result_futures_.resize(length);

    for (std::size_t i = 0; i < length; ++i) {
      int amino_type = static_cast<int>(inputs[i].amino_type);
      std::promise<ModelOutput> promise;
      std::future<ModelOutput> future = promise.get_future();
      result_futures_[i] = std::move(future);

      dispatch_queues_[amino_type].emplace_back(&inputs[i], std::move(promise));
    }

    // 2. 并行启动所有非空类型的异步分发
    std::vector<std::future<void>> dispatch_futures;

    for (int type = 0; type < static_cast<int>(Amino::COUNT); ++type) {
      if (!dispatch_queues_[type].empty() && amino_workers_[type]) {
        std::size_t weight = CalculateWeight(type, dispatch_queues_[type].size());

        dispatch_futures.emplace_back(std::async(std::launch::async, [this, type, weight]() {
          // 非阻塞尝试，失败时主动清理
          while (!scheduler_.TryAcquire(weight)) {
            CleanupFinishedTasks();    // 工作线程自己清理已完成任务
            std::this_thread::sleep_for(std::chrono::microseconds(100));    // 避免CPU空转
          }

          // 成功获取资源，提交任务
          auto task_done_fut = amino_workers_[type]->AcceptTasks(dispatch_queues_[type]);

          // 记录期票，用于后续清理
          {
            std::lock_guard<std::mutex> lock(*mutex_);
            worker_futures_.emplace_back(std::move(task_done_fut), weight);
          }
        }));
      }
    }

    // 等待所有分发完成（此时计算可能还在后台进行）
    for (auto &f : dispatch_futures) { f.wait(); }

    // 等待所有任务计算完成（确保本帧结束）
    for (auto &p : worker_futures_) { p.first.wait(); }

    // 收集结果（按原始顺序）
    for (std::size_t i = 0; i < result_futures_.size(); ++i) {
      out_results[i] = result_futures_[i].get();
    }

    // 清理已完成的任务
    CleanupFinishedTasks();

    // 恢复原始Limit
    scheduler_.SetLimit(original_limit);
  } catch (...) {
    // 异常时也恢复Limit
    scheduler_.SetLimit(original_limit);
    throw;
  }
}
#endif

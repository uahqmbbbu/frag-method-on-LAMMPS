#pragma once
#ifndef LMP_FIX_FRAGMLP_TASK_MANAGER
#define LMP_FIX_FRAGMLP_TASK_MANAGER

#include "fix_amino_struct.h"
#include "fix_model_worker.h"

#include <future>
#include <iostream>
#include <vector>

class TaskManager : public MLPManager {
 public:
  TaskManager(const std::string &model_prefix, torch::ScalarType dtype);
  ~TaskManager() override { amino_workers_.clear(); }

  void ProcessBatch(ModelInput *inputs, std::size_t length,
                    std::vector<ModelOutput> &out_results) override;

 private:
  bool is_cuda_;
  int device_count_;
  std::string model_prefix_;
  torch::ScalarType dtype_;
  const int default_batch_size_ = 64;
  const int default_max_workers_gpu_ = 8;
  const int default_max_workers_cpu_ = 1;
  const int default_max_weight_ = 1000;
  int batch_size_;                // 批处理大小（从环境变量读取）
  int max_concurrent_workers_;    // 最大并发worker数
  int max_concurrent_weight_;    // 最大并发权重阈值（从环境变量FRAG_MAX_WEIGHT读取）

  std::vector<Scheduler> schedulers_;
  std::vector<std::unique_ptr<std::mutex>> device_worker_mtxs_;
  std::vector<std::vector<std::pair<std::future<void>, std::size_t>>> device_worker_futures_;

  void ReadEnv();
  void InitializeModels();
  void InitializeContainer();
  void InitializeSchedulers();

  std::size_t CalculateWeight(int amino_type, int task_count) const;
  void CleanupFinishedTasks(int d);

  std::vector<std::vector<std::unique_ptr<PinnedModelWorker>>> amino_workers_;

  struct Bin {
    int amino_type;
    std::size_t weight;
    std::vector<std::pair<std::size_t, ModelInput *>> items;
  };
  std::vector<Bin> small_batches_;             // 切分后的小批次
  std::vector<Bin *> sorted_small_batches_;    // 排序后的小批次指针

  std::vector<std::size_t> device_loads_;
  // 维度: [device_id][amino_type] -> vector<TaskPackage>
  std::vector<std::vector<std::vector<TaskPackage>>> dispatch_queues_;
  std::vector<std::future<ModelOutput>> result_futures_;

  // 辅助方法
  void PrepareSmallBatches(ModelInput *inputs, std::size_t length);
  int FindBestDeviceForBatch(const Bin *batch);
};

inline TaskManager::TaskManager(const std::string &model_prefix, torch::ScalarType dtype) :
    model_prefix_(model_prefix), dtype_(dtype)
{
  is_cuda_ = torch::cuda::is_available();
  ReadEnv();
  InitializeModels();
  InitializeContainer();
  InitializeSchedulers();
}

inline void TaskManager::ReadEnv()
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
    } else {
      if (is_cuda_) {
        max_concurrent_workers_ = default_max_workers_gpu_;
      } else {
        max_concurrent_workers_ = default_max_workers_cpu_;
      }
      std::cerr << "Warning: Invalid FRAG_MAX_WORKER value: " << max_workers_env
                << ", using default: " << max_concurrent_workers_ << std::endl;
    }
  } else {
    if (is_cuda_) {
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
    } else {
      max_concurrent_weight_ = 0;    // 0表示禁用权重限制
      std::cerr << "Warning: Invalid FRAG_MAX_WEIGHT value: " << max_weight_env
                << ", disabling weight limit." << std::endl;
    }
  } else {
    max_concurrent_weight_ = 0;    // 默认禁用权重限制
  }
}

inline void TaskManager::InitializeModels()
{
  if (is_cuda_) {
    device_count_ = torch::cuda::device_count();
  } else {
    device_count_ = 1;
  }

  // enable the optimize of torch.script
  torch::jit::GraphOptimizerEnabledGuard guard{true};
  torch::jit::setGraphExecutorOptimize(true);

  amino_workers_.clear();
  amino_workers_.resize(device_count_);

  for (int i = 0; i < device_count_; ++i) {
    torch::Device device = (is_cuda_) ? torch::Device(torch::kCUDA, i) : torch::Device(torch::kCPU);

    std::unique_ptr<c10::DeviceGuard> device_guard;
    if (device.is_cuda()) {
      // 只要传入 device 对象，它就会自动切换到对应的 CUDA 设备
      device_guard = std::make_unique<c10::DeviceGuard>(device);
    }

    amino_workers_[i].reserve(static_cast<int>(Amino::COUNT));
    for (int t = 0; t < static_cast<int>(Amino::COUNT); ++t) {
      try {
        std::string model_path = model_prefix_ + AMINONAMES[t] + ".pt";

        amino_workers_[i].emplace_back(
            std::make_unique<PinnedModelWorker>(t,    // 使用氨基酸类型作为worker ID
                                                model_path, device, dtype_,
                                                ModelFactors[t][0],    // energy factor
                                                ModelFactors[t][1],    // force factor
                                                batch_size_    // 使用集中配置的batch size
                                                ));
      } catch (const std::exception &e) {
        throw std::runtime_error("Failed to create ModelWorker for amino type " + AMINONAMES[t] +
                                 " on device " + std::to_string(i) + ": " + e.what());
      }
    }
  }
}

inline void TaskManager::InitializeContainer()
{
  // 初始化小批次容器
  small_batches_.clear();
  small_batches_.reserve(2048);
  sorted_small_batches_.clear();
  sorted_small_batches_.reserve(2048);

  device_loads_.assign(device_count_, 0);

  dispatch_queues_.clear();
  dispatch_queues_.resize(device_count_);
  for (int d = 0; d < device_count_; ++d) {
    dispatch_queues_[d].resize(static_cast<int>(Amino::COUNT));
    for (int a = 0; a < static_cast<int>(Amino::COUNT); ++a) {
      dispatch_queues_[d][a].reserve(2048);
    }
  }
}

inline void TaskManager::InitializeSchedulers()
{
  schedulers_.clear();
  device_worker_mtxs_.clear();
  device_worker_futures_.clear();

  for (int i = 0; i < device_count_; ++i) {
    Scheduler::Limit limit;
    if (max_concurrent_weight_ > 0) {
      limit.max_weight = max_concurrent_weight_;
      limit.max_workers = 0;
    } else {
      limit.max_workers = max_concurrent_workers_;
      limit.max_weight = 0;
    }
    schedulers_.emplace_back(limit);

    device_worker_mtxs_.emplace_back(std::make_unique<std::mutex>());

    device_worker_futures_.emplace_back();
  }
}

inline std::size_t TaskManager::CalculateWeight(int amino_type, int task_count) const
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

inline void TaskManager::CleanupFinishedTasks(int d)
{
  std::lock_guard<std::mutex> lock(*device_worker_mtxs_[d]);
  auto &futures = device_worker_futures_[d];
  auto &scheduler = schedulers_[d];

  futures.erase(std::remove_if(futures.begin(), futures.end(),
                               [&scheduler](auto &p) {
                                 if (p.first.wait_for(std::chrono::seconds(0)) ==
                                     std::future_status::ready) {
                                   scheduler.Release(p.second);
                                   return true;
                                 }
                                 return false;
                               }),
                futures.end());
}

inline void TaskManager::PrepareSmallBatches(ModelInput *inputs, std::size_t length)
{
  small_batches_.clear();
  sorted_small_batches_.clear();

  // 临时按氨基酸类型分组
  std::vector<std::vector<std::pair<std::size_t, ModelInput *>>> temp_groups(
      static_cast<int>(Amino::COUNT));
  for (std::size_t i = 0; i < length; ++i) {
    int type = inputs[i].amino_type;
    temp_groups[type].push_back({i, &inputs[i]});
  }

  // 按batch_size_切分并创建小批次
  for (int type = 0; type < static_cast<int>(Amino::COUNT); ++type) {
    const auto &group = temp_groups[type];
    if (group.empty()) continue;

    for (size_t start = 0; start < group.size(); start += batch_size_) {
      size_t end = std::min(start + batch_size_, group.size());

      Bin small_batch;
      small_batch.amino_type = type;
      small_batch.weight = (end - start) * FIXED_ATOM_COUNTS[type];
      small_batch.items.assign(group.begin() + start, group.begin() + end);

      small_batches_.push_back(std::move(small_batch));
    }
  }

  // 准备排序指针
  for (auto &batch : small_batches_) { sorted_small_batches_.push_back(&batch); }

  // 大任务优先排序
  std::sort(sorted_small_batches_.begin(), sorted_small_batches_.end(),
            [](const Bin *a, const Bin *b) {
              return a->weight > b->weight;
            });
}

inline int TaskManager::FindBestDeviceForBatch(const Bin *batch)
{
  // 直接找当前虚拟负载最轻的设备
  return std::min_element(device_loads_.begin(), device_loads_.end()) - device_loads_.begin();
}

inline void TaskManager::ProcessBatch(ModelInput *inputs, std::size_t length,
                                      std::vector<ModelOutput> &out_results)
{
  if (length == 0) { return; }

  // 保存每个设备的原始Limit
  std::vector<Scheduler::Limit> original_limits(device_count_);
  for (int d = 0; d < device_count_; ++d) { original_limits[d] = schedulers_[d].GetLimit(); }

  // 计算动态Limit
  Scheduler::Limit dynamic_limit;

  for (int d = 0; d < device_count_; ++d) {
    if (max_concurrent_weight_ > 0) {
      // 权重模式：动态调整权重上限
      dynamic_limit.max_weight = std::max(static_cast<std::size_t>(MAX_TYPE_ATOM * batch_size_),
                                          original_limits[d].max_weight);
      dynamic_limit.max_workers = 0;
    } else {
      // worker模式：保持worker数量限制
      dynamic_limit.max_workers = max_concurrent_workers_;
      dynamic_limit.max_weight = 0;
    }
  }

  // 在主线程为每个设备设置动态Limit（在异步分发之前）
  for (int d = 0; d < device_count_; ++d) { schedulers_[d].SetLimit(dynamic_limit); }

  try {
    result_futures_.clear();
    result_futures_.resize(length);
    std::fill(device_loads_.begin(), device_loads_.end(), 0);

    for (int d = 0; d < device_count_; ++d) {
      for (int a = 0; a < static_cast<int>(Amino::COUNT); ++a) { dispatch_queues_[d][a].clear(); }
    }

    // 步骤1：准备小批次
    PrepareSmallBatches(inputs, length);

    // 步骤2：智能负载均衡分配
    for (Bin *batch : sorted_small_batches_) {
      int best_device = FindBestDeviceForBatch(batch);

      // 只更新虚拟负载，不调用TryAcquire
      device_loads_[best_device] += batch->weight;

      // 实际分配任务到设备
      for (const auto &item : batch->items) {
        std::size_t original_idx = item.first;
        ModelInput *input_ptr = item.second;

        std::promise<ModelOutput> prom;
        result_futures_[original_idx] = prom.get_future();

        dispatch_queues_[best_device][batch->amino_type].emplace_back(input_ptr, std::move(prom));
      }
    }

    // 用于追踪每个设备分发进度的 futures
    std::vector<std::future<void>> dispatch_futures;
    dispatch_futures.reserve(device_count_);

    // 对每个设备，发起"独立"的分发线程
    for (int d = 0; d < device_count_; ++d) {
      for (int at = 0; at < static_cast<int>(Amino::COUNT); ++at) {
        auto &tasks = dispatch_queues_[d][at];
        if (tasks.empty()) continue;    // 空车不占道，直接跳过

        // 为每种【非空】的货物开辟独立车道，并行去向 Scheduler 竞争资源
        dispatch_futures.emplace_back(std::async(std::launch::async, [this, d, at, &tasks]() {
          std::size_t w = CalculateWeight(at, tasks.size());
          auto &scheduler = schedulers_[d];

          // 独立排队：当前氨基酸阻塞，不会影响其他氨基酸的并发提交
          while (!scheduler.TryAcquire(w)) {
            CleanupFinishedTasks(d);
            std::this_thread::sleep_for(std::chrono::microseconds(20));
          }

          auto task_fut = amino_workers_[d][at]->AcceptTasks(tasks);

          {
            std::lock_guard<std::mutex> lock(*device_worker_mtxs_[d]);
            device_worker_futures_[d].emplace_back(std::move(task_fut), w);
          }
        }));
      }
    }

    // 等待所有设备的分发完成
    for (auto &df : dispatch_futures) df.wait();

    // 等待所有任务计算完成
    for (int d = 0; d < device_count_; ++d) {
      for (auto &wf : device_worker_futures_[d]) {
        wf.first.wait();    // 等待 AcceptTasks 动作完成
      }
      CleanupFinishedTasks(d);    // 最终清理
    }

    // 收集结果
    out_results.resize(length);
    for (std::size_t i = 0; i < length; ++i) { out_results[i] = result_futures_[i].get(); }

    // 恢复每个设备的原始Limit
    for (int d = 0; d < device_count_; ++d) { schedulers_[d].SetLimit(original_limits[d]); }
  } catch (...) {
    // 异常时也恢复所有设备的Limit
    for (int d = 0; d < device_count_; ++d) { schedulers_[d].SetLimit(original_limits[d]); }
    throw;
  }
}

#endif

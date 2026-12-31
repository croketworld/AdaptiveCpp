/*
 * This file is part of AdaptiveCpp, an implementation of SYCL and C++ standard
 * parallelism for CPUs and GPUs.
 *
 * Copyright The AdaptiveCpp Contributors
 *
 * AdaptiveCpp is released under the BSD 2-Clause "Simplified" License.
 * See file LICENSE in the project root for full license details.
 */
// SPDX-License-Identifier: BSD-2-Clause
#pragma once

#include "../inorder_queue.hpp"
#include "hipSYCL/common/spin_lock.hpp"
#include "hipSYCL/glue/llvm-sscp/jit-reflection/reflection_map.hpp"
#include "hipSYCL/glue/llvm-sscp/jit.hpp"
#include "hipSYCL/runtime/code_object_invoker.hpp"
#include "hipSYCL/runtime/generic/async_worker.hpp"
#include "hipSYCL/runtime/vk/vk_code_object.hpp"
#include "hipSYCL/runtime/vk/vk_native_objects.hpp"
#include "hipSYCL/runtime/vk/vk_profiling.hpp"
#include <mutex>
#include <optional>
#include <vulkan/vulkan_raii.hpp>

namespace hipsycl {
namespace rt {

class vk_hardware_manager;
class vk_hardware_context;
struct vk_alloc_info;

struct vk_staging_allocation {
  vk_alloc_info *src;
  vk_alloc_info *dst;
};

// Describes a potentially strided 3D region in memory. Staging buffers store
// the rows of such regions tightly packed.
struct vk_host_copy_region {
  vk_host_copy_region() = default;
  // Constructs a contiguous region
  vk_host_copy_region(unsigned char *p, std::size_t num_bytes)
      : ptr{p}, row_size{num_bytes}, num_rows{1}, num_slices{1} {}

  std::size_t num_bytes() const { return row_size * num_rows * num_slices; }

  bool is_contiguous() const {
    return (num_rows <= 1 || row_pitch == row_size) &&
           (num_slices <= 1 || slice_pitch == row_size * num_rows);
  }

  // Invokes f(offset in packed representation, pointer to row) for each row
  template <class F> void for_each_row(F &&f) const {
    std::size_t packed_offset = 0;
    for (std::size_t slice = 0; slice < num_slices; ++slice) {
      for (std::size_t row = 0; row < num_rows; ++row) {
        f(packed_offset, ptr + slice * slice_pitch + row * row_pitch);
        packed_offset += row_size;
      }
    }
  }

  unsigned char *ptr = nullptr;
  std::size_t row_size = 0;
  std::size_t num_rows = 0;
  std::size_t num_slices = 0;
  std::size_t row_pitch = 0;
  std::size_t slice_pitch = 0;
};

// Maps command signal value to any temporary memory allocations
// that need freed asynchronously when it completes
struct vk_staging_allocation_map {
public:
  auto insert(uint64_t key, vk_staging_allocation &val);

  vk_staging_allocation get(uint64_t wait_value);

  void erase(uint64_t wait_value);

private:
  std::unordered_map<uint64_t, vk_staging_allocation> _alloc_map;
  mutable std::mutex _mutex;
};

class vk_queue : public inorder_queue {
public:
  vk_queue(vk_hardware_manager *hw_manager, std::size_t device_index);
  ~vk_queue();

  std::shared_ptr<dag_node_event> insert_event() override;
  std::shared_ptr<dag_node_event> create_queue_completion_event() override;

  result submit_memcpy(memcpy_operation &, const dag_node_ptr &) override;
  result submit_kernel(kernel_operation &, const dag_node_ptr &) override;
  result submit_prefetch(prefetch_operation &, const dag_node_ptr &) override;
  result submit_memset(memset_operation &, const dag_node_ptr &) override;

  result submit_queue_wait_for(const dag_node_ptr &evt) override;
  result submit_external_wait_for(const dag_node_ptr &node) override;

  result wait() override;

  device_id get_device() const override;
  void *get_native_type() const override;
  vk_hardware_context *get_dev_ctx() { return _dev_ctx; }
  uint64_t get_semaphore_counter_value() const {
    return _semaphore->getCounterValue();
  }
  vk::Semaphore get_semaphore() { return **_semaphore; }

  result query_status(inorder_queue_status &status) override;

  result submit_sscp_kernel_from_code_object(
      hcf_object_id hcf_object, std::string_view kernel_name,
      const rt::hcf_kernel_info *kernel_info, const rt::range<3> &num_groups,
      const rt::range<3> &group_size, unsigned local_mem_size, void **args,
      std::size_t *arg_sizes, std::size_t num_args,
      const kernel_configuration &config) override;

private:
  // Helper functions
  vk::CommandBuffer begin_command_buffer();
  void end_command_buffer(vk::CommandBuffer &cmd_buf);
  vk::CommandBuffer get_command_buffer();
  void retire_finished_cmd_bufs();

  void submit_command_buffer(vk::CommandBuffer &cmd_buf);

  vk_alloc_info *find_or_create_allocation(vk::DeviceAddress ptr,
                                           std::size_t size);

  void profile_if_enabled(operation &op, const dag_node_ptr &node);

  vk_staging_allocation setup_staging_buffers(vk_alloc_info *src_alloc_info,
                                              vk_alloc_info *dst_alloc_info,
                                              const vk_host_copy_region &src);

  void cleanup_staging_buffers(vk_staging_allocation temp_allocs,
                               const vk_host_copy_region &dst);

  // Members for tracking backend device
  vk_hardware_manager *_hw_manager;
  const std::size_t _device_index;
  vk_hardware_context *_dev_ctx;

  // Members for command submission
  uint32_t _cmd_buf_alloc_size =
      24; // Batch size of command-buffers to allocate
  std::unique_ptr<vk::raii::CommandPool> _cmd_pool;
  vk::raii::CommandBuffers _cmd_bufs; // Owns the RAII lifetime
  std::vector<vk::CommandBuffer> _available_cmd_bufs;
  struct vk_wait_dependency {
    sycl::ext::acpp::vk_event_native_handle handle;
    // The event (co-)owns the semaphore, unless it belongs to the application
    std::shared_ptr<dag_node_event> event;
  };
  struct vk_executing_cmd_buf {
    vk::CommandBuffer cmd_buf;
    // Keeps the query pools referenced by the command-buffer alive until
    // it has completed execution
    std::optional<vk_async_profiling> profiling;
    // Keeps the semaphores that the command-buffer waits on alive
    std::vector<vk_wait_dependency> wait_deps;
  };
  std::map<uint64_t, vk_executing_cmd_buf> _executing_cmd_bufs; // ordered map

  // Members for owned member objects for staging buffers
  vk_staging_allocation_map _staging_allocs;

  // Members for profiling
  std::optional<vk_async_profiling> _profiling;
  bool _dev_has_khr_calibrated_timestamps;

  // Members for command synchronization
  uint64_t _timeline_value = 0;
  // Shared with objects that can outlive the queue, such as events and kernel
  // descriptors, and that need to wait for work submitted by this queue.
  std::shared_ptr<vk::raii::Semaphore> _semaphore;
  // Timeline values of other queues, or of semaphores imported from the
  // application, that the next submission has to wait on
  std::vector<vk_wait_dependency> _wait_deps;
  worker_thread _host_worker;
  mutable std::mutex _mutex;

  // Members for SSCP
  vk_sscp_code_object_invoker _sscp_invoker;
  std::shared_ptr<kernel_cache> _kernel_cache;
  common::spin_lock _sscp_submission_spin_lock;
  glue::jit::cxx_argument_mapper _arg_mapper;
  kernel_configuration _config;
  glue::jit::reflection_map _reflection_map;
};

} // namespace rt
} // namespace hipsycl

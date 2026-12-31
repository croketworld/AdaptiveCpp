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

#include "../inorder_queue_event.hpp"
#include "hipSYCL/runtime/vk/vk_native_objects.hpp"
#include <memory>
#include <vulkan/vulkan_raii.hpp>

namespace hipsycl {
namespace rt {

class vk_hardware_context;

class vk_node_event : public inorder_queue_event<vk::Semaphore>,
                      public vk_native_event_provider {
public:
  using backend_event_type = vk::Semaphore;

  // Does not keep a reference to the queue, because the event can outlive it
  vk_node_event(vk_hardware_context *dev_ctx, device_id dev,
                std::shared_ptr<vk::raii::Semaphore> semaphore, uint64_t val);

  bool is_complete() const override;
  void wait() override;

  backend_event_type get_event() const;
  device_id get_device() const;

  backend_event_type request_backend_event() override;
  uint64_t get_signal_val() const;

  sycl::ext::acpp::vk_event_native_handle
  get_native_event_handle() const override;

private:
  vk_hardware_context *_dev_ctx;
  device_id _dev;
  std::shared_ptr<vk::raii::Semaphore> _semaphore;
  uint64_t _signal_val; // Timeline value of semaphore when submission complete
};

// Event constructed from a timeline semaphore that the runtime does not own,
// used to import synchronization points of an application that submits its own
// work to Vulkan.
class vk_imported_node_event : public inorder_queue_event<vk::Semaphore>,
                               public vk_native_event_provider {
public:
  using backend_event_type = vk::Semaphore;

  vk_imported_node_event(vk::Device device,
                         sycl::ext::acpp::vk_event_native_handle handle);

  bool is_complete() const override;
  void wait() override;

  backend_event_type request_backend_event() override;

  sycl::ext::acpp::vk_event_native_handle
  get_native_event_handle() const override;

private:
  vk::Device _device;
  sycl::ext::acpp::vk_event_native_handle _handle;
};

} // namespace rt
} // namespace hipsycl

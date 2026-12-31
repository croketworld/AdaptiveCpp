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

#include "runtime_test_suite.hpp"

#include <hipSYCL/common/filesystem.hpp>

#include <algorithm>
#include <string>
#include <system_error>

namespace fs = hipsycl::common::filesystem;

BOOST_AUTO_TEST_SUITE(filesystem_tests)

// Paths are UTF-8 on all platforms, independently of the active code page
BOOST_AUTO_TEST_CASE(utf8_paths) {
  // "acpp-ñ-日本.bin"
  const std::string name = "acpp-\xC3\xB1-\xE6\x97\xA5\xE6\x9C\xAC.bin";
  const std::string directory =
      fs::persistent_storage::get().get_jit_cache_dir();
  const std::string path = fs::join_path(directory, name);
  const std::string data{"a\r\n\0b\n", 6};

  BOOST_CHECK_EQUAL(fs::filename(path), name);

  BOOST_REQUIRE(fs::atomic_write(path, data));
  BOOST_CHECK(fs::exists(path));

  std::string content;
  BOOST_CHECK(fs::read_file(path, content));
  BOOST_CHECK(content == data);

  std::error_code error;
  const auto files = fs::list_regular_files(directory, ".bin", error);
  BOOST_CHECK(!error);
  BOOST_CHECK(std::find(files.begin(), files.end(), path) != files.end());

  BOOST_CHECK(fs::remove(path));
  BOOST_CHECK(!fs::exists(path));
  BOOST_CHECK(!fs::read_file(path, content));
}

BOOST_AUTO_TEST_SUITE_END()

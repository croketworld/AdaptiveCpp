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
#include "hipSYCL/common/filesystem.hpp"
#include "hipSYCL/common/appdb.hpp"
#include "hipSYCL/common/config.hpp"
#include "hipSYCL/common/stable_running_hash.hpp"
#include "hipSYCL/common/debug.hpp"

#include "hipSYCL/common/settings.hpp"

#include <fstream>
#include <memory>
#include <random>
#include <cassert>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
#include <system_error>

#ifndef _WIN32
#include <dlfcn.h>
#include <unistd.h>
#include <sys/types.h>
#include <pwd.h>
#include <limits.h>
#else
#include <windows.h> 
#endif

#include HIPSYCL_CXX_FILESYSTEM_HEADER
namespace fs = HIPSYCL_CXX_FILESYSTEM_NAMESPACE;


namespace hipsycl {
namespace common {
namespace filesystem {

namespace {


template<class T>
inline T random_number() {
  thread_local std::random_device rd;
  thread_local std::mt19937 gen{rd()};
  thread_local std::uniform_int_distribution<T> distribution{0};

  return distribution(gen);
}

}


#ifdef _WIN32
std::wstring to_native_path(const std::string& path) {
  if(path.empty())
    return {};

  UINT code_page = CP_UTF8;
  DWORD flags = MB_ERR_INVALID_CHARS;
  int size = MultiByteToWideChar(code_page, flags, path.data(),
                                 static_cast<int>(path.size()), nullptr, 0);
  if(size <= 0) {
    // Not valid UTF-8, so assume active code page
    code_page = CP_ACP;
    flags = 0;
    size = MultiByteToWideChar(code_page, flags, path.data(),
                               static_cast<int>(path.size()), nullptr, 0);
    if(size <= 0)
      return {};
  }

  std::wstring result(size, L'\0');
  MultiByteToWideChar(code_page, flags, path.data(),
                      static_cast<int>(path.size()), result.data(), size);
  return result;
}

std::string from_native_path(const std::wstring& path) {
  if(path.empty())
    return {};

  int size = WideCharToMultiByte(CP_UTF8, 0, path.data(),
                                 static_cast<int>(path.size()), nullptr, 0,
                                 nullptr, nullptr);
  if(size <= 0)
    return {};

  std::string result(size, '\0');
  WideCharToMultiByte(CP_UTF8, 0, path.data(), static_cast<int>(path.size()),
                      result.data(), size, nullptr, nullptr);
  return result;
}
#endif

namespace {

fs::path make_path(const std::string& p) {
#ifdef _WIN32
  return fs::path{to_native_path(p)};
#else
  return fs::path{p};
#endif
}

std::string to_string(const fs::path& p) {
#ifdef _WIN32
  return from_native_path(p.wstring());
#else
  return p.string();
#endif
}

#ifdef _WIN32
fs::path get_module_path(HMODULE handle) {
  std::vector<wchar_t> path_buffer(MAX_PATH);
  for(;;) {
    const DWORD size = static_cast<DWORD>(path_buffer.size());
    const DWORD copied = GetModuleFileNameW(handle, path_buffer.data(), size);
    if(copied == 0)
      return {};
    // If the buffer is too small, the path is truncated to the buffer size
    if(copied < size)
      return fs::path{std::wstring{path_buffer.data(), copied}};
    path_buffer.resize(path_buffer.size() * 2);
  }
}
#endif

}

std::string get_lib_directory() {

  fs::path lib_path;
#ifndef _WIN32
  Dl_info info;
  if (dladdr(reinterpret_cast<void*>(&get_install_directory), &info)) {
    lib_path = fs::path{info.dli_fname}.parent_path();
  }
#else
  std::string library_name = HIPSYCL_COMMON_LIBRARY_NAME;
  if(HMODULE handle = GetModuleHandleA(library_name.c_str()))
    lib_path = get_module_path(handle).parent_path();
#endif
  if(lib_path.empty() || !fs::is_directory(lib_path)) {
    return join_path(HIPSYCL_INSTALL_PREFIX, "lib");
  }
  return to_string(lib_path);
}

std::string get_install_directory() {
  auto lib_path = make_path(get_lib_directory());
  if(lib_path.has_parent_path())
    return to_string(lib_path.parent_path());
  return to_string(lib_path);
}


std::string get_this_executable_path(std::string* filename,
                                    std::string* directory) {
  auto get_path = []() -> fs::path {
#ifndef _WIN32
    char result[PATH_MAX];
    ssize_t num_read = readlink("/proc/self/exe", result, PATH_MAX);
    if (num_read >= 0 && num_read <= PATH_MAX - 1) {
      result[num_read] = '\0';
      return fs::path{result};
    }
    return {};
#else
    return get_module_path(nullptr);
#endif
  };

  fs::path path = get_path();
  if(filename)
    *filename = to_string(path.filename());
  if(directory)
    *directory = to_string(path.parent_path());
  return to_string(path);
}

std::string join_path(const std::string& base, const std::string& extra) {
  return to_string(make_path(base) / make_path(extra));
}

std::string
join_path(const std::string &base,
          const std::vector<std::string> &additional_components) {
  std::string current = base;
  for(const auto& extra : additional_components) {
    current = join_path(current, extra);
  }
  return current;
}

std::vector<std::string> list_regular_files(const std::string& directory, std::error_code &EC) {
  fs::path p = make_path(directory);
  std::vector<std::string> result;
  for(const fs::directory_entry& entry : fs::directory_iterator(p, EC)) {
    if(fs::is_regular_file(entry.status())) {
      result.push_back(to_string(entry.path()));
    }
  }
  return result;
}

std::vector<std::string> list_regular_files(const std::string& directory,
                                            const std::string& extension,
                                            std::error_code &EC) { 
  
  auto all_files = list_regular_files(directory, EC);
  std::vector<std::string> result;
  for(const auto& f : all_files) {
    if(to_string(make_path(f).extension()) == extension)
      result.push_back(f);
  }
  return result;
}

ACPP_COMMON_EXPORT std::string filename(const std::string& path) {
  return to_string(make_path(path).filename());
}

bool exists(const std::string& path) {
  return fs::exists(make_path(path));
}

std::string absolute(const std::string& path) {
  return to_string(fs::absolute(make_path(path)));
}

bool read_file(const std::string& filename, std::string& out) {
  std::ifstream file{make_path(filename),
                     std::ios::in | std::ios::binary | std::ios::ate};
  if(!file.is_open())
    return false;

  const std::streamsize file_size = file.tellg();
  if(file_size < 0)
    return false;
  file.seekg(0, std::ios::beg);

  std::string content;
  content.resize(static_cast<std::size_t>(file_size));
  file.read(content.data(), file_size);
  if(file.gcount() != file_size)
    return false;

  out = std::move(content);
  return true;
}

bool atomic_write(const std::string &filename, const std::string &data) {
  fs::path p = make_path(filename);

  std::string temp_file = std::to_string(random_number<std::size_t>())+".tmp";
  fs::path tmp_path = p.parent_path() / temp_file;

  std::ofstream ostr{tmp_path, std::ios::binary|std::ios::out|std::ios::trunc};
  
  if(!ostr.is_open())
    return false;
  
  ostr.write(data.data(), data.size());
  ostr.close();

  // Renaming can legitimately fail; in particular, Windows does not allow
  // replacing a file that another process currently has open or has loaded as
  // a DLL. This must not throw, because callers rely on the return value and
  // may invoke this function from destructors.
  std::error_code error;
  if(!ostr.fail())
    fs::rename(tmp_path, p, error);

  if(ostr.fail() || error) {
    std::error_code remove_error;
    fs::remove(tmp_path, remove_error);
    return false;
  }

  return true;
}

bool remove(const std::string &filename) {
  try {
    return fs::remove(make_path(filename));
  } catch (const fs::filesystem_error &err) {}
  return false;
}

persistent_storage &persistent_storage::get() {
  static persistent_storage t;
  return t;
}

persistent_storage::persistent_storage() {

  auto get_home = [](std::string &home_out, std::string &subdirectory) -> bool {
#ifndef _WIN32
    if(const char* home = std::getenv("XDG_DATA_HOME")) {
      home_out = home;
      subdirectory = "acpp";
      return true;
    }

    if (const char* home = std::getenv("HOME")) {
      home_out = home;
      subdirectory = ".acpp";
      return true;
    }

    const char* home = getpwuid(getuid())->pw_dir;
    if(home) {
      home_out = home;
      subdirectory = ".acpp";
      return true;
    }
#else
    if (const wchar_t* lad = _wgetenv(L"LOCALAPPDATA")) {
      home_out = from_native_path(lad);
      subdirectory = "acpp";
      return true;
    }
#endif
    return false;
  };

  if(!settings::try_retrieve_settings_variable("appdb_dir", _base_dir)) {
    std::string home, subdirectory;
    if (get_home(home, subdirectory)) {
      _base_dir = join_path(home, subdirectory);
    } else {
      _base_dir = to_string(fs::current_path() / ".acpp");
    }
  }

  std::string app_path = get_this_executable_path();
  _this_app_dir = generate_app_dir(app_path);

   _jit_cache_dir = join_path(_this_app_dir, "jit-cache");

  fs::create_directories(make_path(_base_dir));
  fs::create_directories(make_path(_this_app_dir));
  fs::create_directories(make_path(_jit_cache_dir));

  _this_app_db = std::make_unique<db::appdb>(generate_appdb_path(app_path));
}

std::string persistent_storage::generate_app_dir(const std::string& app_path) const {
  std::string app_subdirectory = "global";
  if(!app_path.empty()) {
    std::string app_filename = filename(app_path);

    stable_running_hash h;
    h(app_path.data(), app_path.size());
    app_subdirectory = app_filename + "-" + std::to_string(h.get_current_hash());
  }

  return join_path(_base_dir, std::vector<std::string>{"apps", app_subdirectory});
}

std::string persistent_storage::generate_app_db_filename() const {
  auto version = db::appdb::format_version;
  return "app.v"+std::to_string(version)+".db";
}

std::string persistent_storage::generate_appdb_path(const std::string& app_path) const {
  return join_path(generate_app_dir(app_path), generate_app_db_filename());
}

}
}
}


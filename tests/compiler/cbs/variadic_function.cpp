// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=omp --acpp-use-accelerated-cpu -O3
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s
// RUN: %acpp %s -o %t --acpp-targets=generic -O3
// RUN: env ACPP_VISIBILITY_MASK=omp %t | FileCheck %s

#include <cstdarg>
#include <iostream>

#include <sycl/sycl.hpp>

// Functions that use va_start must not be inlined into the kernel
int sum(int count, ...) {
  va_list args;
  va_start(args, count);
  int result = 0;
  for (int i = 0; i < count; ++i)
    result += va_arg(args, int);
  va_end(args);
  return result;
}

int main() {
  sycl::queue q;
  int *data = sycl::malloc_shared<int>(4, q);

  q.parallel_for(sycl::nd_range<1>{4, 2}, [=](sycl::nd_item<1> item) {
     int i = static_cast<int>(item.get_global_linear_id());
     data[i] = sum(3, i, 10, 100);
     sycl::group_barrier(item.get_group());
   }).wait();

  // CHECK: 110
  // CHECK: 111
  // CHECK: 112
  // CHECK: 113
  for (int i = 0; i < 4; ++i)
    std::cout << data[i] << std::endl;

  sycl::free(data, q);
  return 0;
}

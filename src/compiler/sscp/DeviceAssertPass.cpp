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
#include "hipSYCL/compiler/sscp/DeviceAssertPass.hpp"


#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/InstrTypes.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/ConvertUTF.h>


namespace hipsycl {
namespace compiler {

namespace {

llvm::Type* getCharPtrType(llvm::Module* M, unsigned AS = 0) {
#if LLVM_VERSION_MAJOR >= 16
    return llvm::PointerType::get(M->getContext(), AS);
#else
    return llvm::PointerType::get(llvm::Type::getInt8Ty(M->getContext()), AS);
#endif
}

// void __assert_fail(const char * assertion, const char * file, unsigned int line, const char * function);
// void  __glibcxx_assert_fail(const char* __file, int __line, const char* __function, const char* __condition)
//_ZSt21__glibcxx_assert_failPKciS0_S0_(ptr noundef, i32 noundef, ptr noundef, ptr noundef) local_unnamed_addr #0

static const char* AssertFailBuiltinName = "__acpp_sscp_assert_fail";
static const char* GlibcxxAssertFailBuiltinName = "__acpp_sscp_glibcxx_assert_fail";

llvm::Function* getAssertFailBuiltin(llvm::Module& M) {
  if(auto* F = M.getFunction(AssertFailBuiltinName))
    return F;
  else {
    llvm::SmallVector<llvm::Type*> ParamTs;
    // assertion
    ParamTs.push_back(getCharPtrType(&M));
    // file
    ParamTs.push_back(getCharPtrType(&M));
    // line
    ParamTs.push_back(llvm::Type::getInt32Ty(M.getContext()));
    // function name
    ParamTs.push_back(getCharPtrType(&M));

    auto FC = M.getOrInsertFunction(AssertFailBuiltinName,
                                    llvm::FunctionType::get(llvm::Type::getVoidTy(M.getContext()),
                                                            llvm::ArrayRef<llvm::Type *>{ParamTs},
                                                            false));
    llvm::Function *NewDeclaration = llvm::dyn_cast<llvm::Function>(FC.getCallee());
    NewDeclaration->setLinkage(llvm::GlobalValue::LinkageTypes::ExternalLinkage);
    return NewDeclaration;
  }
}

llvm::Function* getGlibcxxAssertFailBuiltin(llvm::Module& M) {
  if(auto* F = M.getFunction(GlibcxxAssertFailBuiltinName))
    return F;
  else {
    llvm::SmallVector<llvm::Type*> ParamTs;
    // file
    ParamTs.push_back(getCharPtrType(&M));
    // line
    ParamTs.push_back(llvm::Type::getInt32Ty(M.getContext()));
    // function name
    ParamTs.push_back(getCharPtrType(&M));
    // assertion
    ParamTs.push_back(getCharPtrType(&M));

    auto FC = M.getOrInsertFunction(GlibcxxAssertFailBuiltinName,
                                    llvm::FunctionType::get(llvm::Type::getVoidTy(M.getContext()),
                                                            llvm::ArrayRef<llvm::Type *>{ParamTs},
                                                            false));
    llvm::Function *NewDeclaration = llvm::dyn_cast<llvm::Function>(FC.getCallee());
    NewDeclaration->setLinkage(llvm::GlobalValue::LinkageTypes::ExternalLinkage);
    return NewDeclaration;
  }
}

void replaceAssertFunction(llvm::Module &M, llvm::StringRef FunctionName,
                           llvm::Function *Replacement) {
  if(auto* F = M.getFunction(FunctionName)) {
    F->replaceAllUsesWith(Replacement);
    F->dropAllReferences();
    F->eraseFromParent();
  }
}

llvm::Constant* createString(llvm::Module& M, llvm::StringRef Content) {
  auto* Initializer = llvm::ConstantDataArray::getString(M.getContext(), Content);
  auto *GV = new llvm::GlobalVariable(M, Initializer->getType(), true,
                                      llvm::GlobalValue::PrivateLinkage, Initializer,
                                      "__acpp_assert_string");
  return llvm::ConstantExpr::getPointerCast(GV, getCharPtrType(&M));
}

// Converts a constant UTF-16 string, or returns "unknown" if this is not possible
std::string convertWideString(llvm::Value* V) {
  auto* GV = llvm::dyn_cast<llvm::GlobalVariable>(V->stripPointerCasts());
  if(!GV || !GV->hasInitializer())
    return "unknown";
  auto* Data = llvm::dyn_cast<llvm::ConstantDataSequential>(GV->getInitializer());
  if(!Data || !Data->getElementType()->isIntegerTy(16))
    return "unknown";

  llvm::SmallVector<llvm::UTF16> WideString;
  for(unsigned I = 0; I < Data->getNumElements(); ++I) {
    auto Char = static_cast<llvm::UTF16>(Data->getElementAsInteger(I));
    if(Char == 0)
      break;
    WideString.push_back(Char);
  }
  std::string Result;
  if(!llvm::convertUTF16ToUTF8String(WideString, Result))
    return "unknown";
  return Result;
}

// Handles assert() of the Microsoft C runtime:
// void _wassert(const wchar_t* assertion, const wchar_t* file, unsigned line);
void replaceWideAssertFunction(llvm::Module &M, llvm::StringRef FunctionName) {
  auto* F = M.getFunction(FunctionName);
  if(!F || !F->isDeclaration() || F->arg_size() != 3)
    return;

  llvm::SmallVector<llvm::CallInst*> Calls;
  for(auto* U : F->users()) {
    auto* CI = llvm::dyn_cast<llvm::CallInst>(U);
    if(CI && CI->getCalledOperand() == F)
      Calls.push_back(CI);
  }

  for(auto* CI : Calls) {
    llvm::Value *Args[] = {createString(M, convertWideString(CI->getArgOperand(0))),
                           createString(M, convertWideString(CI->getArgOperand(1))),
                           CI->getArgOperand(2), createString(M, "unknown")};
    llvm::IRBuilder<> Builder{CI};
    Builder.CreateCall(getAssertFailBuiltin(M), Args);
    CI->eraseFromParent();
  }
}

} // namespace

llvm::PreservedAnalyses DeviceAssertPass::run(llvm::Module &M,
                                            llvm::ModuleAnalysisManager &MAM) {

  static const char* OriginalAssertFail = "__assert_fail";
  static const char* OriginalGlibcxxAssertFail = "_ZSt21__glibcxx_assert_failPKciS0_S0_";
  replaceAssertFunction(M, OriginalAssertFail, getAssertFailBuiltin(M));
  replaceAssertFunction(M, OriginalGlibcxxAssertFail, getGlibcxxAssertFailBuiltin(M));
  replaceWideAssertFunction(M, "_wassert");

  return llvm::PreservedAnalyses::none();
}
}
}


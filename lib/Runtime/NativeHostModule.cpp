// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "NativeHostModule.h"

#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/SelfExecutorProcessControl.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/TargetParser/Host.h"

#include <atomic>
#include <cstddef>
#include <limits>
#include <type_traits>

namespace tensor_ir::rt {

// A mismatch is an ABI break: bump TENSOR_IR_ARG_LAYOUT_VERSION_1 with it.
static_assert(std::is_standard_layout_v<Any>);
static_assert(std::is_standard_layout_v<TensorView>);
static_assert(sizeof(Any) == sizeof(TensorIRArgLayoutV1));
static_assert(alignof(Any) == alignof(TensorIRArgLayoutV1));
static_assert(offsetof(Any, typeIndex) ==
              offsetof(TensorIRArgLayoutV1, typeIndex));
static_assert(offsetof(Any, ptr) == offsetof(TensorIRArgLayoutV1, value));
static_assert(offsetof(Any, tensorView) ==
              offsetof(TensorIRArgLayoutV1, value));
static_assert(offsetof(Any, scalar) == offsetof(TensorIRArgLayoutV1, value));
static_assert(sizeof(TypeIndex) == sizeof(TensorIRArgLayoutV1::typeIndex));
static_assert(sizeof(ElementType) ==
              sizeof(TensorIRTensorViewLayoutV1::elementType));
static_assert(sizeof(ElementType) == sizeof(TensorIRScalarValueLayoutV1::type));
static_assert(sizeof(TensorView) == sizeof(TensorIRTensorViewLayoutV1));
static_assert(offsetof(TensorView, data) ==
              offsetof(TensorIRTensorViewLayoutV1, data));
static_assert(offsetof(TensorView, ndim) ==
              offsetof(TensorIRTensorViewLayoutV1, ndim));
static_assert(offsetof(TensorView, shape) ==
              offsetof(TensorIRTensorViewLayoutV1, shape));
static_assert(offsetof(TensorView, stride) ==
              offsetof(TensorIRTensorViewLayoutV1, stride));
static_assert(offsetof(TensorView, elementType) ==
              offsetof(TensorIRTensorViewLayoutV1, elementType));
static_assert(static_cast<int32_t>(TypeIndex::kNone) ==
              TENSOR_IR_ARG_KIND_NONE);
static_assert(static_cast<int32_t>(TypeIndex::kPointer) ==
              TENSOR_IR_ARG_KIND_POINTER);
static_assert(static_cast<int32_t>(TypeIndex::kTensor) ==
              TENSOR_IR_ARG_KIND_TENSOR);
static_assert(static_cast<int32_t>(TypeIndex::kScalar) ==
              TENSOR_IR_ARG_KIND_SCALAR);
static_assert(sizeof(ScalarValue) == sizeof(TensorIRScalarValueLayoutV1));
static_assert(offsetof(ScalarValue, type) ==
              offsetof(TensorIRScalarValueLayoutV1, type));
static_assert(offsetof(ScalarValue, bits) ==
              offsetof(TensorIRScalarValueLayoutV1, bits));

/// Shared by all modules, with no platform plugins or process-symbol search.
/// Our objects have no imports and never unwind across the host ABI.
class NativeHostLoader {
public:
  NativeHostLoader() {
    auto memory = llvm::jitlink::InProcessMemoryManager::Create();
    if (!memory) {
      error = llvm::toString(memory.takeError());
      return;
    }
    auto control = llvm::orc::SelfExecutorProcessControl::Create();
    if (!control) {
      error = llvm::toString(control.takeError());
      return;
    }
    session =
        std::make_unique<llvm::orc::ExecutionSession>(std::move(*control));
    layer = std::make_unique<llvm::orc::ObjectLinkingLayer>(*session,
                                                            std::move(*memory));
  }
  ~NativeHostLoader() {
    if (session) {
      if (auto error = session->endSession()) {
        session->reportError(std::move(error));
      }
    }
  }

  std::unique_ptr<llvm::orc::ExecutionSession> session;
  std::unique_ptr<llvm::orc::ObjectLinkingLayer> layer;
  std::atomic<uint64_t> nextId{0};
  std::string error;
};

NativeHostModule::NativeHostModule(std::shared_ptr<NativeHostLoader> loader,
                                   llvm::orc::JITDylib &dylib)
    : loader_(std::move(loader)), dylib_(dylib),
      tracker_(dylib.createResourceTracker()) {}
NativeHostModule::~NativeHostModule() {
  if (auto error = tracker_->remove()) {
    loader_->session->reportError(std::move(error));
  }
  if (auto error = loader_->session->removeJITDylib(dylib_)) {
    loader_->session->reportError(std::move(error));
  }
}

StatusOr<std::unique_ptr<NativeHostModule>>
NativeHostModule::load(const HostModule &host, llvm::StringRef entrySymbol) {
  if (host.abiVersion != TENSOR_IR_HOST_ABI_VERSION_1) {
    return Status::NotSupported("Unsupported native host ABI version");
  }
  llvm::Triple process(llvm::sys::getProcessTriple());
  llvm::Triple target(host.triple);
  // ELF does not encode the calling convention's OS. Check persisted metadata
  // before inspecting the object's architecture and container.
  if (target.getArch() != process.getArch() ||
      target.getOS() != process.getOS() ||
      (process.isOSWindows() &&
       target.getEnvironment() != process.getEnvironment()) ||
      target.getObjectFormat() != llvm::Triple::ELF) {
    return Status::NotSupported(
        "Native host target triple is incompatible with this process");
  }
  auto buffer = llvm::MemoryBuffer::getMemBufferCopy(
      llvm::StringRef(host.bytes.data(), host.bytes.size()), entrySymbol);
  auto object =
      llvm::object::ObjectFile::createObjectFile(buffer->getMemBufferRef());
  if (!object) {
    return Status::InvalidArgument("Invalid native host object: " +
                                   llvm::toString(object.takeError()));
  }
  if (!(*object)->isRelocatableObject() ||
      (*object)->getArch() != target.getArch() || !(*object)->isELF() ||
      (*object)->isLittleEndian() != process.isLittleEndian()) {
    return Status::NotSupported(
        "Native host object is incompatible with this process");
  }
  // Keep the import allow-list empty, including for externally supplied objects.
  for (auto symbol : (*object)->symbols()) {
    auto flags = symbol.getFlags();
    if (!flags) {
      return Status::InvalidArgument(llvm::toString(flags.takeError()));
    }
    if (*flags & llvm::object::SymbolRef::SF_Undefined) {
      return Status::NotSupported("Native host object has unsupported imports");
    }
  }
  static auto loader = std::make_shared<NativeHostLoader>();
  if (!loader->error.empty()) {
    return Status::NotSupported("Cannot create native host loader: " +
                                loader->error);
  }
  auto &dylib = loader->session->createBareJITDylib(
      "tensor_ir_host_" + std::to_string(loader->nextId++));
  auto result =
      std::unique_ptr<NativeHostModule>(new NativeHostModule(loader, dylib));
  if (auto error = loader->layer->add(result->tracker_, std::move(buffer))) {
    return Status::InvalidArgument("Cannot load native host object: " +
                                   llvm::toString(std::move(error)));
  }
  auto entry = loader->session->lookup({&dylib}, entrySymbol);
  if (!entry) {
    return Status::NotFound("Cannot resolve native host entry: " +
                            llvm::toString(entry.takeError()));
  }
  result->entry_ = entry->getAddress().toPtr<TensorIRHostEntryV1>();

  llvm::StringRef graphName = entrySymbol;
  if (graphName.consume_front(TENSOR_IR_HOST_ENTRY_PREFIX) &&
      graphName.consume_back(TENSOR_IR_ENTRY_SUFFIX)) {
    std::string checkSymbol = (llvm::Twine(TENSOR_IR_CHECK_ENTRY_PREFIX) +
                               graphName + TENSOR_IR_ENTRY_SUFFIX)
                                  .str();
    if (auto check = loader->session->lookup({&dylib}, checkSymbol)) {
      result->checkEntry_ = check->getAddress().toPtr<TensorIRCheckEntryV1>();
    } else {
      llvm::consumeError(check.takeError());
    }
  }
  return result;
}

} // namespace tensor_ir::rt

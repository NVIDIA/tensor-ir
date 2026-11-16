// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "NativeHostModule.h"

#include "llvm/ExecutionEngine/JITLink/JITLinkMemoryManager.h"
#include "llvm/ExecutionEngine/Orc/ObjectLinkingLayer.h"
#include "llvm/ExecutionEngine/Orc/SelfExecutorProcessControl.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/Endian.h"
#include "llvm/TargetParser/Host.h"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstring>

namespace tensor_ir::rt {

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

static StatusOr<uint64_t>
findLaunchStorageSize(const llvm::object::ObjectFile &object) {
  for (const llvm::object::SymbolRef &symbol : object.symbols()) {
    llvm::Expected<llvm::StringRef> name = symbol.getName();
    if (!name) {
      return Status::InvalidArgument(llvm::toString(name.takeError()));
    }
    if (*name != TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL) {
      continue;
    }
    llvm::Expected<llvm::object::section_iterator> section =
        symbol.getSection();
    if (!section) {
      return Status::InvalidArgument(llvm::toString(section.takeError()));
    }
    llvm::Expected<uint64_t> address = symbol.getAddress();
    if (!address) {
      return Status::InvalidArgument(llvm::toString(address.takeError()));
    }
    if (*section == object.section_end()) {
      return Status::InvalidArgument(
          "Native host launch storage size is not defined in a section");
    }
    if ((*section)->isBSS()) {
      return 0;
    }
    llvm::Expected<llvm::StringRef> contents = (*section)->getContents();
    if (!contents) {
      return Status::InvalidArgument(llvm::toString(contents.takeError()));
    }
    uint64_t sectionAddress = (*section)->getAddress();
    uint64_t offset = *address - sectionAddress;
    if (*address < sectionAddress || offset > contents->size() ||
        contents->size() - offset < sizeof(uint64_t)) {
      return Status::InvalidArgument(
          "Native host launch storage size lies outside its section");
    }
    return llvm::support::endian::read64(contents->data() + offset,
                                         object.isLittleEndian()
                                             ? llvm::endianness::little
                                             : llvm::endianness::big);
  }
  return Status::NotFound("Cannot resolve native host launch storage size: "
                          "symbol " TENSOR_IR_LAUNCH_STORAGE_SIZE_SYMBOL
                          " is not defined");
}

StatusOr<uint64_t>
NativeHostModule::readLaunchStorageSize(const HostModule &host) {
  auto object =
      llvm::object::ObjectFile::createObjectFile(llvm::MemoryBufferRef(
          llvm::StringRef(host.bytes.data(), host.bytes.size()), "host"));
  if (!object) {
    return Status::InvalidArgument("Invalid native host object: " +
                                   llvm::toString(object.takeError()));
  }
  return findLaunchStorageSize(**object);
}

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
NativeHostModule::load(const HostModule &host, llvm::StringRef entrypoint) {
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
  std::string entrySymbol = (llvm::Twine(TENSOR_IR_HOST_ENTRY_PREFIX) +
                             entrypoint + TENSOR_IR_ENTRY_SUFFIX)
                                .str();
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
  TIR_ASSIGN_OR_RETURN(uint64_t launchStorageSize,
                       findLaunchStorageSize(**object));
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

  std::string checkSymbol = (llvm::Twine(TENSOR_IR_CHECK_ENTRY_PREFIX) +
                             entrypoint + TENSOR_IR_ENTRY_SUFFIX)
                                .str();
  auto check = loader->session->lookup({&dylib}, checkSymbol);
  if (!check) {
    return Status::NotFound("Cannot resolve native host check entry: " +
                            llvm::toString(check.takeError()));
  }
  result->checkEntry_ = check->getAddress().toPtr<TensorIRCheckEntryV1>();
  result->launchStorageSize_ = launchStorageSize;
  return result;
}

int32_t NativeHostModule::invoke(void *userData, TensorIRLaunchFnV1 launch,
                                 PackedArgs args, LaunchStorage storage) const {
  assert(storage.size >= launchStorageSize_ &&
         (launchStorageSize_ == 0 ||
          (storage.ptr && reinterpret_cast<uintptr_t>(storage.ptr) %
                                  LaunchStorage::kAlignment ==
                              0)) &&
         "launch storage is too small or misaligned");
  // Compiled host code is not instrumented; zero-filling the storage lets
  // MemorySanitizer accept the launch arguments that it writes there.
  if (launchStorageSize_ != 0) {
    std::memset(storage.ptr, 0, launchStorageSize_);
  }
  TensorIRHostRuntimeV1 runtime{sizeof(TensorIRHostRuntimeV1),
                                TENSOR_IR_HOST_ABI_VERSION_1, userData, launch,
                                storage.ptr};
  return entry_(&runtime, args.data(), args.size());
}

} // namespace tensor_ir::rt

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "tensor_ir/Artifact/TensorIRArtifactCodec.h"

#include "tensor_ir/Artifact/Schema/Artifact_generated.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include "flatbuffers/flatbuffers.h"

using mlir::FailureOr;
using mlir::nv_tensor_ir::ArchPortability;
using mlir::nv_tensor_ir::SmTarget;
using mlir::nv_tensor_ir::Status;
using mlir::nv_tensor_ir::StatusOr;

namespace tensor_ir::rt {

namespace {
namespace schema = ::tensor_ir::rt::schema;

static_assert(static_cast<uint8_t>(schema::ElementType::Bool) == 0);
static_assert(static_cast<uint8_t>(schema::ElementType::F16) == 1);
static_assert(static_cast<uint8_t>(schema::ElementType::BF16) == 2);
static_assert(static_cast<uint8_t>(schema::ElementType::F32) == 3);
static_assert(static_cast<uint8_t>(schema::ElementType::F64) == 4);
static_assert(static_cast<uint8_t>(schema::ElementType::F8E4M3FN) == 5);
static_assert(static_cast<uint8_t>(schema::ElementType::F8E5M2) == 6);
static_assert(static_cast<uint8_t>(schema::ElementType::SI8) == 7);
static_assert(static_cast<uint8_t>(schema::ElementType::SI16) == 8);
static_assert(static_cast<uint8_t>(schema::ElementType::SI32) == 9);
static_assert(static_cast<uint8_t>(schema::ElementType::SI64) == 10);
static_assert(static_cast<uint8_t>(schema::ElementType::UI8) == 11);
static_assert(static_cast<uint8_t>(schema::ElementType::UI16) == 12);
static_assert(static_cast<uint8_t>(schema::ElementType::UI32) == 13);
static_assert(static_cast<uint8_t>(schema::ElementType::UI64) == 14);
static_assert(static_cast<uint8_t>(schema::ElementType::F4E2M1FN) == 15);
static_assert(static_cast<uint8_t>(schema::ElementType::F8E8M0FNU) == 16);

constexpr uint32_t kTensorIRArtifactVersion = 5;

schema::ArchPortability toSchema(ArchPortability portability) {
  switch (portability) {
  case ArchPortability::portable:
    return schema::ArchPortability::Portable;
  case ArchPortability::family_portable:
    return schema::ArchPortability::FamilyPortable;
  case ArchPortability::arch_conditional:
    return schema::ArchPortability::ArchConditional;
  }
  llvm_unreachable("unrecognized ArchPortability");
}

StatusOr<ArchPortability> fromSchema(schema::ArchPortability portability) {
  switch (portability) {
  case schema::ArchPortability::Portable:
    return ArchPortability::portable;
  case schema::ArchPortability::FamilyPortable:
    return ArchPortability::family_portable;
  case schema::ArchPortability::ArchConditional:
    return ArchPortability::arch_conditional;
  }
  return Status::InvalidArgument(
      "serialized TensorIRArtifact has an invalid arch portability");
}

/// schema::ElementType mirrors ElementType 1:1 (see Artifact.fbs), so this is
/// total -- every ElementType has a schema counterpart.
schema::ElementType toSchema(ElementType type) {
  switch (type) {
  case ElementType::Bool:
    return schema::ElementType::Bool;
  case ElementType::F16:
    return schema::ElementType::F16;
  case ElementType::BF16:
    return schema::ElementType::BF16;
  case ElementType::F32:
    return schema::ElementType::F32;
  case ElementType::F64:
    return schema::ElementType::F64;
  case ElementType::F8E4M3FN:
    return schema::ElementType::F8E4M3FN;
  case ElementType::F8E5M2:
    return schema::ElementType::F8E5M2;
  case ElementType::SI8:
    return schema::ElementType::SI8;
  case ElementType::SI16:
    return schema::ElementType::SI16;
  case ElementType::SI32:
    return schema::ElementType::SI32;
  case ElementType::SI64:
    return schema::ElementType::SI64;
  case ElementType::UI8:
    return schema::ElementType::UI8;
  case ElementType::UI16:
    return schema::ElementType::UI16;
  case ElementType::UI32:
    return schema::ElementType::UI32;
  case ElementType::UI64:
    return schema::ElementType::UI64;
  case ElementType::F4E2M1FN:
    return schema::ElementType::F4E2M1FN;
  case ElementType::F8E8M0FNU:
    return schema::ElementType::F8E8M0FNU;
  }
  llvm_unreachable("unrecognized ElementType");
}

StatusOr<ElementType> fromSchema(schema::ElementType type) {
  switch (type) {
  case schema::ElementType::Bool:
    return ElementType::Bool;
  case schema::ElementType::F16:
    return ElementType::F16;
  case schema::ElementType::BF16:
    return ElementType::BF16;
  case schema::ElementType::F32:
    return ElementType::F32;
  case schema::ElementType::F64:
    return ElementType::F64;
  case schema::ElementType::F8E4M3FN:
    return ElementType::F8E4M3FN;
  case schema::ElementType::F8E5M2:
    return ElementType::F8E5M2;
  case schema::ElementType::SI8:
    return ElementType::SI8;
  case schema::ElementType::SI16:
    return ElementType::SI16;
  case schema::ElementType::SI32:
    return ElementType::SI32;
  case schema::ElementType::SI64:
    return ElementType::SI64;
  case schema::ElementType::UI8:
    return ElementType::UI8;
  case schema::ElementType::UI16:
    return ElementType::UI16;
  case schema::ElementType::UI32:
    return ElementType::UI32;
  case schema::ElementType::UI64:
    return ElementType::UI64;
  case schema::ElementType::F4E2M1FN:
    return ElementType::F4E2M1FN;
  case schema::ElementType::F8E8M0FNU:
    return ElementType::F8E8M0FNU;
  }
  return Status::InvalidArgument(
      "serialized TensorIRArtifact has an invalid element type");
}

StatusOr<ArgDesc> decodeArgDesc(schema::ArgDesc kind, const void *value) {
  switch (kind) {
  case schema::ArgDesc::TensorArgDesc: {
    const auto *tensorArg = static_cast<const schema::TensorArgDesc *>(value);
    TIR_ASSIGN_OR_RETURN(ElementType elementType,
                         fromSchema(tensorArg->element_type()));
    llvm::SmallVector<int64_t> staticShape;
    if (const auto *shape = tensorArg->shape()) {
      staticShape.assign(shape->begin(), shape->end());
    }
    std::optional<llvm::SmallVector<int64_t>> staticStrides;
    if (const auto *strides = tensorArg->strides()) {
      staticStrides.emplace(strides->begin(), strides->end());
    }
    TIR_ASSIGN_OR_RETURN(
        auto desc, TensorArgDesc::create(
                       elementType, staticShape,
                       staticStrides ? std::optional<llvm::ArrayRef<int64_t>>(
                                           *staticStrides)
                                     : std::nullopt));
    return ArgDesc(std::move(desc));
  }
  case schema::ArgDesc::ScalarArgDesc: {
    const auto *scalarArg = static_cast<const schema::ScalarArgDesc *>(value);
    TIR_ASSIGN_OR_RETURN(ElementType elementType,
                         fromSchema(scalarArg->element_type()));
    TIR_ASSIGN_OR_RETURN(auto desc, ScalarArgDesc::create(elementType));
    return ArgDesc(std::move(desc));
  }
  case schema::ArgDesc::NONE:
  default:
    return Status::InvalidArgument(
        "serialized TensorIRArtifact has a malformed argument descriptor");
  }
}

} // namespace

// Stays out of the anonymous namespace above so its name matches
// TensorIRArtifact.h's `friend class TensorIRArtifactEncoder;` declaration.

/// Builds the TensorIRArtifact FlatBuffers table -- the only place
/// TensorIRArtifact and its generated schema type meet. All nested pieces
/// share one builder, passed in by the caller and held by reference here
/// instead of threaded through every helper argument.
class TensorIRArtifactEncoder {
public:
  explicit TensorIRArtifactEncoder(::flatbuffers::FlatBufferBuilder &builder)
      : builder_(builder) {}

  ::flatbuffers::Offset<schema::TensorIRArtifact>
  encode(const TensorIRArtifact &artifact) {
    std::vector<::flatbuffers::Offset<schema::Kernel>> kernelOffsets;
    for (const Kernel &kernel : artifact.kernels) {
      std::optional<schema::GridDimensions> staticGrid;
      if (kernel.staticGrid) {
        staticGrid.emplace((*kernel.staticGrid)[0], (*kernel.staticGrid)[1],
                           (*kernel.staticGrid)[2]);
      }
      kernelOffsets.push_back(schema::CreateKernel(
          builder_, builder_.CreateString(kernel.name), kernel.usesPDL,
          staticGrid ? &*staticGrid : nullptr));
    }
    std::vector<::flatbuffers::Offset<schema::Entrypoint>> entrypointOffsets;
    for (const Entrypoint &entrypoint : artifact.entrypoints) {
      std::vector<::flatbuffers::Offset<void>> offsets;
      std::vector<schema::ArgDesc> kinds;
      for (const ArgDesc &desc : entrypoint.args) {
        schema::ArgDesc kind;
        offsets.push_back(encodeArgDesc(desc, kind));
        kinds.push_back(kind);
      }
      auto args = builder_.CreateVector(offsets);
      auto argsType = builder_.CreateVector(kinds);
      entrypointOffsets.push_back(schema::CreateEntrypoint(
          builder_, builder_.CreateString(entrypoint.name), argsType, args));
    }
    auto moduleNameOffset = builder_.CreateString(artifact.moduleName);
    auto kernels = builder_.CreateVector(kernelOffsets);
    auto entrypoints = builder_.CreateVector(entrypointOffsets);

    schema::SmTarget archStruct(artifact.arch.getComputeCapabilityVersion(),
                                toSchema(artifact.arch.getPortability()));
    schema::DeviceModule binaryType;
    auto binaryOffset = encodeDeviceImage(artifact.binary, binaryType);

    ::flatbuffers::Offset<schema::HostModule> hostModule;
    {
      const auto &host = artifact.hostModule;
      auto bytes = builder_.CreateVector(
          reinterpret_cast<const uint8_t *>(host.bytes.data()),
          host.bytes.size());
      hostModule = schema::CreateHostModule(builder_, bytes,
                                            builder_.CreateString(host.triple));
    }

    return schema::CreateTensorIRArtifact(
        builder_, kTensorIRArtifactVersion, moduleNameOffset, &archStruct,
        binaryType, binaryOffset, kernels, hostModule, entrypoints,
        builder_.CreateString(artifact.getRemarks().str()));
  }

private:
  ::flatbuffers::Offset<void>
  encodeDeviceImage(const DeviceImage &binary,
                    schema::DeviceModule &binaryType) {
    return std::visit(
        [&](const auto &b) -> ::flatbuffers::Offset<void> {
          auto bytesOffset = builder_.CreateVector(
              reinterpret_cast<const uint8_t *>(b.bytes.data()),
              b.bytes.size());
          using T = std::decay_t<decltype(b)>;
          if constexpr (std::is_same_v<T, Cubin>) {
            binaryType = schema::DeviceModule::Cubin;
            return schema::CreateCubin(builder_, bytesOffset).Union();
          } else {
            static_assert(std::is_same_v<T, TileIRBytecode>);
            binaryType = schema::DeviceModule::TileIRBytecode;
            std::optional<schema::BcVersion> versionStruct;
            if (b.version) {
              versionStruct.emplace(b.version->getMajor(),
                                    b.version->getMinor(), b.version->getTag());
            }
            return schema::CreateTileIRBytecode(builder_, bytesOffset,
                                                versionStruct ? &*versionStruct
                                                              : nullptr)
                .Union();
          }
        },
        binary);
  }

  ::flatbuffers::Offset<void> encodeArgDesc(const ArgDesc &arg,
                                            schema::ArgDesc &kind) {
    schema::ElementType elementType = toSchema(getElementType(arg));
    if (std::holds_alternative<ScalarArgDesc>(arg)) {
      kind = schema::ArgDesc::ScalarArgDesc;
      return schema::CreateScalarArgDesc(builder_, elementType).Union();
    }
    const auto &desc = std::get<TensorArgDesc>(arg);
    kind = schema::ArgDesc::TensorArgDesc;
    auto staticShape =
        builder_.CreateVector(desc.shape().data(), desc.shape().size());
    // The strides vector's presence (null vs. non-null, not emptiness) is
    // the hasExplicitStrides signal (see decodeArgDesc).
    ::flatbuffers::Offset<::flatbuffers::Vector<int64_t>> staticStrides;
    if (desc.hasExplicitStrides()) {
      staticStrides =
          builder_.CreateVector(desc.strides().data(), desc.strides().size());
    }
    return schema::CreateTensorArgDesc(builder_, elementType, staticShape,
                                       staticStrides)
        .Union();
  }

  ::flatbuffers::FlatBufferBuilder &builder_;
};

namespace {

StatusOr<DeviceImage> decodeDeviceImage(schema::DeviceModule kind,
                                        const void *value) {
  switch (kind) {
  case schema::DeviceModule::Cubin: {
    const auto *cubin = static_cast<const schema::Cubin *>(value);
    if (!cubin || !cubin->bytes()) {
      return Status::InvalidArgument(
          "serialized TensorIRArtifact is missing cubin bytes");
    }
    llvm::SmallVector<char, 0> bytes(cubin->bytes()->begin(),
                                     cubin->bytes()->end());
    return DeviceImage(Cubin{std::move(bytes)});
  }
  case schema::DeviceModule::TileIRBytecode: {
    const auto *tileir = static_cast<const schema::TileIRBytecode *>(value);
    if (!tileir || !tileir->bytes()) {
      return Status::InvalidArgument(
          "serialized TensorIRArtifact is missing TileIR bytecode bytes");
    }
    llvm::SmallVector<char, 0> bytes(tileir->bytes()->begin(),
                                     tileir->bytes()->end());
    std::optional<::mlir::cuda_tile::BytecodeVersion> version;
    if (const schema::BcVersion *v = tileir->version()) {
      version = ::mlir::cuda_tile::BytecodeVersion::fromVersion(
          v->major_version(), v->minor_version(), v->tag());
      if (!version) {
        return Status::InvalidArgument(
            "serialized TensorIRArtifact has an unsupported bytecode "
            "version");
      }
    }
    return DeviceImage(TileIRBytecode{std::move(bytes), version});
  }
  case schema::DeviceModule::NONE:
  default:
    return Status::InvalidArgument(
        "serialized TensorIRArtifact has a malformed binary");
  }
}

StatusOr<std::unique_ptr<TensorIRArtifact>>
decodeTensorIRArtifact(const schema::TensorIRArtifact &payload) {
  if (payload.version() != kTensorIRArtifactVersion) {
    return Status::NotSupported("serialized TensorIRArtifact version " +
                                std::to_string(payload.version()) +
                                " is not supported");
  }
  const auto *host = payload.host_module();
  if (!host) {
    return Status::InvalidArgument(
        "serialized TensorIRArtifact requires a host module");
  }
  HostModule hostModule{
      llvm::SmallVector<char, 0>(host->bytes()->begin(), host->bytes()->end()),
      host->triple()->str()};
  std::vector<Kernel> kernels;
  for (const schema::Kernel *metadata : *payload.kernels()) {
    std::optional<std::array<int32_t, 3>> staticGrid;
    if (const schema::GridDimensions *grid = metadata->static_grid()) {
      staticGrid = {grid->x(), grid->y(), grid->z()};
    }
    kernels.push_back(
        Kernel{metadata->name()->str(), metadata->uses_pdl(), staticGrid});
  }
  std::vector<Entrypoint> entrypoints;
  for (const schema::Entrypoint *entrypoint : *payload.entrypoints()) {
    std::vector<ArgDesc> args;
    if (const auto *values = entrypoint->args()) {
      for (::flatbuffers::uoffset_t index = 0; index < values->size();
           ++index) {
        TIR_ASSIGN_OR_RETURN(ArgDesc desc,
                             decodeArgDesc(entrypoint->args_type()->Get(index),
                                           values->Get(index)));
        args.push_back(std::move(desc));
      }
    }
    entrypoints.push_back(
        Entrypoint{entrypoint->name()->str(), std::move(args)});
  }

  const schema::SmTarget *archStruct = payload.arch();
  if (!archStruct) {
    return Status::InvalidArgument(
        "serialized TensorIRArtifact is missing its compute target");
  }
  TIR_ASSIGN_OR_RETURN(ArchPortability portability,
                       fromSchema(archStruct->arch_portability()));
  FailureOr<SmTarget> arch =
      SmTarget::fromCc(archStruct->compute_capability(), portability);
  if (failed(arch)) {
    return Status::InvalidArgument(
        "serialized TensorIRArtifact has an invalid compute target");
  }

  TIR_ASSIGN_OR_RETURN(
      DeviceImage binary,
      decodeDeviceImage(payload.device_module_type(), payload.device_module()));

  return TensorIRArtifact::create(
      payload.module_name()->str(), std::move(binary), *arch,
      std::move(kernels), std::move(entrypoints), std::move(hostModule),
      payload.remarks_yaml() ? payload.remarks_yaml()->str() : std::string());
}

class FlatBufferMemoryBuffer final : public llvm::MemoryBuffer {
public:
  explicit FlatBufferMemoryBuffer(::flatbuffers::DetachedBuffer buffer)
      : buffer_(std::move(buffer)) {
    const char *begin = reinterpret_cast<const char *>(buffer_.data());
    init(begin, begin + buffer_.size(), /*RequiresNullTerminator=*/false);
  }

  BufferKind getBufferKind() const override { return MemoryBuffer_Malloc; }

  llvm::StringRef getBufferIdentifier() const override { return "Artifact"; }

private:
  ::flatbuffers::DetachedBuffer buffer_;
};

} // namespace

StatusOr<std::unique_ptr<TensorIRArtifact>>
deserializeArtifact(llvm::MemoryBufferRef bytes) {
  llvm::StringRef data = bytes.getBuffer();
  if (data.empty()) {
    return Status::InvalidArgument("cannot deserialize an empty buffer");
  }
  // VerifyTensorIRArtifactBuffer() below checks both the file identifier and
  // overall structure safely, without risking a short-buffer read.
  ::flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t *>(data.data()), data.size());
  if (!schema::VerifyTensorIRArtifactBuffer(verifier)) {
    return Status::InvalidArgument(
        "serialized artifact is not a valid FlatBuffer");
  }
  const schema::TensorIRArtifact *payload =
      schema::GetTensorIRArtifact(data.data());
  return decodeTensorIRArtifact(*payload);
}

StatusOr<std::unique_ptr<llvm::MemoryBuffer>>
serializeArtifact(const TensorIRArtifact &artifact) {
  ::flatbuffers::FlatBufferBuilder builder;
  auto payload = TensorIRArtifactEncoder(builder).encode(artifact);
  schema::FinishTensorIRArtifactBuffer(builder, payload);
  return std::unique_ptr<llvm::MemoryBuffer>(
      std::make_unique<FlatBufferMemoryBuffer>(builder.Release()));
}

} // namespace tensor_ir::rt

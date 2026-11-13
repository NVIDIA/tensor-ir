add_tensor_ir_ut(TensorIRArtifactCodecTests
  SRCS ArtifactCodecTests.cpp ArtifactMetadataTests.cpp
  LINK_LIBS
  NVTensorIR::Artifact
)

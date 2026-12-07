add_tensor_ir_library(NVTensorIRIterationSpaceAnalysis
  Boundary.cpp
  Coalesce.cpp
  Finalize.cpp
  IterationSpace.cpp
  Merge.cpp
  Partition.cpp
  Printer.cpp
  Propagate.cpp
  Simplify.cpp
  Symbols.cpp

  LINK_LIBS PUBLIC
  NVTensorIR::Analysis
  NVTensorIR::Dialect
  NVTensorIR::PolyExprs
)

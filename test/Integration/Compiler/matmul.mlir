// RUN: tensor_ir-compiler %s --split-input-file --run --verify
// RUN: tensor_ir-compiler %s --split-input-file --tile-size=2x2 --run --verify
// RUN: tensor_ir-compiler %s --split-input-file --tile-size=8x8 --run --verify

module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<8x8xf32>, // (M, K)
    %b: tensor<8x8xf32>) -> ( // (K, N)
      tensor<8x8xf32>) { // (M, N)
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>
    results %c : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<8x16xf32>, // (M, K)
    %b: tensor<16x8xf32>) -> ( // (K, N)
      tensor<8x8xf32>) { // (M, N)
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<8x16xf32>, tensor<16x8xf32>) -> tensor<8x8xf32>
    results %c : tensor<8x8xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<8x32xf32>, // (M, K)
    %b: tensor<32x16xf32>) -> ( // (K, N)
      tensor<8x16xf32>) { // (M, N)
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<8x32xf32>, tensor<32x16xf32>) -> tensor<8x16xf32>
    results %c : tensor<8x16xf32>
  }
}

// -----

module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<128x64xf32>, // (M, K)
    %b: tensor<64x128xf32>) -> ( // (K, N)
      tensor<128x128xf32>) { // (M, N)
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    results %c : tensor<128x128xf32>
  }
}

// -----

// The graph selects its tile size, which --tile-size overrides.
module {
  nv_tensor_ir.graph @matmul_f32_static(
    %a: tensor<128x64xf32>, // (M, K)
    %b: tensor<64x128xf32>) -> ( // (K, N)
      tensor<128x128xf32>) attributes {tile_size = array<i32: 32, 32>} { // (M, N)
    %c = "nv_tensor_ir.matmul"(%a, %b) : (tensor<128x64xf32>, tensor<64x128xf32>) -> tensor<128x128xf32>
    results %c : tensor<128x128xf32>
  }
}

// RUN: %PYTHON %S/Inputs/rewrite.py %s --factor 3 --axis -1 | FileCheck %s --implicit-check-not=tt.load --implicit-check-not=tt.store --implicit-check-not=arith.addf

// The probe must follow both roots through the diamond. The rewrite must
// preserve the shared sum in both multiply slots and in the other branch.
// CHECK: compile_status: REWRITTEN
// CHECK: selected_axis: 2
// CHECK: tt.func public @shared_sum
// CHECK: %[[A:[^ ]+]] = tt.load
// CHECK: %[[B:[^ ]+]] = tt.load
// CHECK: %[[SUM:[^ ]+]] = arith.addf %[[A]], %[[B]] : tensor<12xf32>
// CHECK: %[[SQUARE:[^ ]+]] = arith.mulf %[[SUM]], %[[SUM]] : tensor<12xf32>
// CHECK: %[[DIFF:[^ ]+]] = arith.subf %[[SUM]], %[[A]] : tensor<12xf32>
// CHECK: %[[RESULT:[^ ]+]] = arith.addf %[[SQUARE]], %[[DIFF]] : tensor<12xf32>
// CHECK: tt.store {{[^,]+}}, %[[RESULT]],
// CHECK: tt.return

module {
  tt.func public @shared_sum(%a: !tt.ptr<f32>, %b: !tt.ptr<f32>, %y: !tt.ptr<f32>, %n: i32, %pitch: i32) {
    %row = tt.get_program_id x : i32
    %tile = tt.get_program_id z : i32
    %row64 = arith.extsi %row : i32 to i64
    %pitch64 = arith.extsi %pitch : i32 to i64
    %off = arith.muli %row64, %pitch64 : i64
    %tile64 = arith.extsi %tile : i32 to i64
    %four = arith.constant 4 : i64
    %base = arith.muli %tile64, %four : i64
    %bv = tt.splat %base : i64 -> tensor<4xi64>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %r64 = arith.extsi %r : tensor<4xi32> to tensor<4xi64>
    %idx = arith.addi %bv, %r64 : tensor<4xi64>
    %nw = arith.extsi %n : i32 to i64
    %nv = tt.splat %nw : i64 -> tensor<4xi64>
    %mask = arith.cmpi slt, %idx, %nv : tensor<4xi64>
    %ar = tt.addptr %a, %off : !tt.ptr<f32>, i64
    %br = tt.addptr %b, %off : !tt.ptr<f32>, i64
    %yr = tt.addptr %y, %off : !tt.ptr<f32>, i64
    %ap = tt.splat %ar : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %bp = tt.splat %br : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %yp = tt.splat %yr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %aa = tt.addptr %ap, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %ba = tt.addptr %bp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %ya = tt.addptr %yp, %idx : tensor<4x!tt.ptr<f32>>, tensor<4xi64>
    %zero = arith.constant dense<0.0> : tensor<4xf32>
    %av = tt.load %aa, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %bv2 = tt.load %ba, %mask, %zero : tensor<4x!tt.ptr<f32>>
    %sum = arith.addf %av, %bv2 : tensor<4xf32>
    %square = arith.mulf %sum, %sum : tensor<4xf32>
    %diff = arith.subf %sum, %av : tensor<4xf32>
    %out = arith.addf %square, %diff : tensor<4xf32>
    tt.store %ya, %out, %mask : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}

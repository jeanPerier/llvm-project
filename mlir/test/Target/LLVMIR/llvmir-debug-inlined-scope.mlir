// RUN: mlir-translate -mlir-to-llvmir %s | FileCheck %s

// The variable of an inlined callee is described in the callee, inlined in
// the function, whose scope the caller part of the location leaves implicit.
// A declaration created for the inlined code is not described by the
// subprogram of the callee.
#file = #llvm.di_file<"t.f90" in "/d">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Fortran95, file = #file, isOptimized = false, emissionKind = Full>
#int = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "integer", sizeInBits = 32, encoding = DW_ATE_signed>
#caller = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file, name = "caller", file = #file, line = 1, scopeLine = 1, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#callee = #llvm.di_subprogram<id = distinct[2]<>, compileUnit = #cu, scope = #file, name = "callee", file = #file, line = 10, scopeLine = 10, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#var = #llvm.di_local_variable<scope = #callee, name = "x", file = #file, line = 11, type = #int>
#inlined = loc(callsite(fused<#callee>["t.f90":11:5] at "t.f90":3:3))

llvm.func @alloc(i64) -> !llvm.ptr loc(#inlined)

llvm.func @caller() {
  %c1 = llvm.mlir.constant(1 : i64) : i64
  %p = llvm.call @alloc(%c1) : (i64) -> !llvm.ptr loc(#inlined)
  llvm.intr.dbg.declare #var = %p : !llvm.ptr loc(fused<#var>[#inlined])
  llvm.return loc("t.f90":4:1)
} loc(fused<#caller>["t.f90":1:1])

// CHECK: declare ptr @alloc(i64){{$}}
// CHECK: define void @caller() !dbg ![[CALLER:[0-9]+]]
// CHECK: #dbg_declare(ptr %{{.*}}, ![[VAR:[0-9]+]], !DIExpression(), ![[LOC:[0-9]+]])
// CHECK-DAG: ![[VAR]] = !DILocalVariable(name: "x", scope: ![[CALLEE:[0-9]+]],
// CHECK-DAG: ![[CALLEE]] = distinct !DISubprogram(name: "callee",
// CHECK-DAG: ![[LOC]] = !DILocation(line: 11, column: 5, scope: ![[CALLEE]], inlinedAt: ![[CALL:[0-9]+]])
// CHECK-DAG: ![[CALL]] = !DILocation(line: 3, column: 3, scope: ![[CALLER]])

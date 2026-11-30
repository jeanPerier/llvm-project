// RUN: mlir-translate --mlir-to-llvmir --split-input-file %s | FileCheck %s

// The function was filtered out of this module, but a static local survives.
// Translating the global reaches the block first through its full subprogram,
// whose retained import describes the same block through a recursive parent.
#file = #llvm.di_file<"test.f90" in ".">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Fortran90, file = #file>
#self = #llvm.di_subprogram<recId = distinct[1]<>, isRecSelf = true>
#body = #llvm.di_lexical_block<scope = #self, file = #file, line = 4, id = distinct[2]<>>
#mod = #llvm.di_module<name = "m">
#import = #llvm.di_imported_entity<tag = DW_TAG_imported_module, scope = #body, entity = #mod>
#sp = #llvm.di_subprogram<recId = distinct[1]<>, id = distinct[3]<>, compileUnit = #cu, scope = #file, name = "p", file = #file, line = 2, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>, retainedNodes = [#import]>
#fullBody = #llvm.di_lexical_block<scope = #sp, file = #file, line = 4, id = distinct[2]<>>
#int = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "integer", sizeInBits = 32, encoding = DW_ATE_signed>
#saved = #llvm.di_global_variable<scope = #fullBody, name = "s", file = #file, line = 6, type = #int, isLocalToUnit = true, isDefined = true>
llvm.mlir.global internal @s(42 : i32) {dbg_exprs = [#llvm.di_global_variable_expression<var = #saved, expr = <>>]} : i32

// CHECK-DAG: distinct !DIGlobalVariable(name: "s", scope: ![[BLOCK:[0-9]+]],
// CHECK-DAG: ![[BLOCK]] = distinct !DILexicalBlock(scope: ![[SP:[0-9]+]],
// CHECK-DAG: ![[SP]] = distinct !DISubprogram(name: "p"
// CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK]],

// -----

// Blocks of different subprograms are different blocks, even with one id.
#file = #llvm.di_file<"test.f90" in ".">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Fortran90, file = #file>
#sp1 = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file, name = "f1", file = #file, line = 1, scopeLine = 1, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#sp2 = #llvm.di_subprogram<id = distinct[2]<>, compileUnit = #cu, scope = #file, name = "f2", file = #file, line = 10, scopeLine = 10, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#lb1 = #llvm.di_lexical_block<scope = #sp1, file = #file, line = 2, column = 3, id = distinct[3]<>>
#lb2 = #llvm.di_lexical_block<scope = #sp2, file = #file, line = 12, column = 3, id = distinct[3]<>>
llvm.func @f1() {
  llvm.return loc(fused<#lb1>["test.f90":3:3])
} loc(fused<#sp1>["test.f90":1:1])
llvm.func @f2() {
  llvm.return loc(fused<#lb2>["test.f90":13:3])
} loc(fused<#sp2>["test.f90":10:1])

// CHECK: define void @f1()
// CHECK: ret void, !dbg ![[RET1:[0-9]+]]
// CHECK: define void @f2()
// CHECK: ret void, !dbg ![[RET2:[0-9]+]]
// CHECK-DAG: ![[SP1:[0-9]+]] = distinct !DISubprogram(name: "f1"
// CHECK-DAG: ![[SP2:[0-9]+]] = distinct !DISubprogram(name: "f2"
// CHECK-DAG: ![[RET1]] = !DILocation(line: 3, column: 3, scope: ![[LB1:[0-9]+]])
// CHECK-DAG: ![[LB1]] = distinct !DILexicalBlock(scope: ![[SP1]], file: !{{[0-9]+}}, line: 2, column: 3)
// CHECK-DAG: ![[RET2]] = !DILocation(line: 13, column: 3, scope: ![[LB2:[0-9]+]])
// CHECK-DAG: ![[LB2]] = distinct !DILexicalBlock(scope: ![[SP2]], file: !{{[0-9]+}}, line: 12, column: 3)

// -----

// A nested block is not its parent, even with the parent's id.
#file = #llvm.di_file<"t.f90" in "/d">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Fortran95, file = #file, isOptimized = false, emissionKind = Full>
#int = #llvm.di_basic_type<tag = DW_TAG_base_type, name = "integer", sizeInBits = 32, encoding = DW_ATE_signed>
#sp = #llvm.di_subprogram<id = distinct[1]<>, compileUnit = #cu, scope = #file, name = "f", file = #file, line = 1, scopeLine = 1, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>>
#outer = #llvm.di_lexical_block<scope = #sp, file = #file, line = 2, column = 1, id = distinct[2]<>>
#inner = #llvm.di_lexical_block<scope = #outer, file = #file, line = 4, column = 1, id = distinct[2]<>>
#vOuter = #llvm.di_local_variable<scope = #outer, name = "x", file = #file, line = 3, type = #int>
#vInner = #llvm.di_local_variable<scope = #inner, name = "x", file = #file, line = 5, type = #int>
llvm.func @f() {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %a1 = llvm.alloca %c1 x i32 : (i32) -> !llvm.ptr
  %a2 = llvm.alloca %c1 x i32 : (i32) -> !llvm.ptr
  llvm.intr.dbg.declare #vOuter = %a1 : !llvm.ptr loc(fused<#outer>["t.f90":3:1])
  llvm.intr.dbg.declare #vInner = %a2 : !llvm.ptr loc(fused<#inner>["t.f90":5:1])
  llvm.return loc(fused<#inner>["t.f90":6:1])
} loc(fused<#sp>["t.f90":1:1])

// CHECK-LABEL: define void @f()
// CHECK-DAG: !DILocalVariable(name: "x", scope: ![[OUTER:[0-9]+]], file: !{{[0-9]+}}, line: 3
// CHECK-DAG: !DILocalVariable(name: "x", scope: ![[INNER:[0-9]+]], file: !{{[0-9]+}}, line: 5
// CHECK-DAG: ![[OUTER]] = distinct !DILexicalBlock(scope: !{{[0-9]+}}, file: !{{[0-9]+}}, line: 2, column: 1)
// CHECK-DAG: ![[INNER]] = distinct !DILexicalBlock(scope: ![[OUTER]], file: !{{[0-9]+}}, line: 4, column: 1)

// -----

// Two copies of a subprogram retain an import in the same block. Each copy
// completes its own block, which is not the block of the other copy.
#file = #llvm.di_file<"test.f90" in ".">
#cu = #llvm.di_compile_unit<id = distinct[0]<>, sourceLanguage = DW_LANG_Fortran95, file = #file, emissionKind = Full>
#mod = #llvm.di_module<name = "m", isDecl = true>
#self1 = #llvm.di_subprogram<recId = distinct[1]<>, isRecSelf = true>
#lb1Self = #llvm.di_lexical_block<scope = #self1, file = #file, line = 4, column = 3, id = distinct[10]<>>
#imp1 = #llvm.di_imported_entity<tag = DW_TAG_imported_module, scope = #lb1Self, entity = #mod, file = #file>
#sp1 = #llvm.di_subprogram<recId = distinct[1]<>, id = distinct[2]<>, compileUnit = #cu, scope = #file, name = "f1", file = #file, line = 1, scopeLine = 1, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>, retainedNodes = [#imp1]>
#lb1 = #llvm.di_lexical_block<scope = #sp1, file = #file, line = 4, column = 3, id = distinct[10]<>>
#self2 = #llvm.di_subprogram<recId = distinct[3]<>, isRecSelf = true>
#lb2Self = #llvm.di_lexical_block<scope = #self2, file = #file, line = 4, column = 3, id = distinct[10]<>>
#imp2 = #llvm.di_imported_entity<tag = DW_TAG_imported_module, scope = #lb2Self, entity = #mod, file = #file>
#sp2 = #llvm.di_subprogram<recId = distinct[3]<>, id = distinct[4]<>, compileUnit = #cu, scope = #file, name = "f2", file = #file, line = 1, scopeLine = 1, subprogramFlags = Definition, type = #llvm.di_subroutine_type<>, retainedNodes = [#imp2]>
#lb2 = #llvm.di_lexical_block<scope = #sp2, file = #file, line = 4, column = 3, id = distinct[10]<>>
llvm.func @f1() {
  llvm.return loc(fused<#lb1>["test.f90":5:3])
} loc(fused<#sp1>["test.f90":1:1])
llvm.func @f2() {
  llvm.return loc(fused<#lb2>["test.f90":5:3])
} loc(fused<#sp2>["test.f90":1:1])

// CHECK: define void @f1()
// CHECK: ret void, !dbg ![[RET1:[0-9]+]]
// CHECK: define void @f2()
// CHECK: ret void, !dbg ![[RET2:[0-9]+]]
// CHECK-DAG: ![[SP1:[0-9]+]] = distinct !DISubprogram(name: "f1", {{.*}}retainedNodes: ![[NODES1:[0-9]+]])
// CHECK-DAG: ![[SP2:[0-9]+]] = distinct !DISubprogram(name: "f2", {{.*}}retainedNodes: ![[NODES2:[0-9]+]])
// CHECK-DAG: ![[NODES1]] = !{![[IMP1:[0-9]+]]}
// CHECK-DAG: ![[NODES2]] = !{![[IMP2:[0-9]+]]}
// CHECK-DAG: ![[IMP1]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[LB1:[0-9]+]],
// CHECK-DAG: ![[IMP2]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[LB2:[0-9]+]],
// CHECK-DAG: ![[LB1]] = distinct !DILexicalBlock(scope: ![[SP1]], file: !{{[0-9]+}}, line: 4, column: 3)
// CHECK-DAG: ![[LB2]] = distinct !DILexicalBlock(scope: ![[SP2]], file: !{{[0-9]+}}, line: 4, column: 3)
// CHECK-DAG: ![[RET1]] = !DILocation(line: 5, column: 3, scope: ![[LB1]])
// CHECK-DAG: ![[RET2]] = !DILocation(line: 5, column: 3, scope: ![[LB2]])

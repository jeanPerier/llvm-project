// RUN: mlir-translate --mlir-to-llvmir %s | FileCheck %s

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

! RUN: mkdir -p %t && %flang_fc1 -module-dir %t -emit-hlfir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | FileCheck %s --check-prefix=FIR
! RUN: %flang_fc1 -module-dir %t -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

! The USE statements of a module record the accessibility of the names they
! make visible. The users of the module are described with the names that it
! exports.

module origin
  integer :: orig_x = 72
  integer :: orig_y = 73
end module

module facade
  use origin
  use origin, only: ren => orig_y
  private
  public :: run
contains
  subroutine run
    print *, orig_x, ren
  end subroutine
end module

subroutine client
  use facade
  call run
end subroutine

! FIR-DAG: #fir.scope<module "facade", uses = [#fir.use<"origin", private, #{{loc[0-9]*}}>, #fir.use<"origin", only [<"ren" -> "orig_y" private>], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>

! The module procedure imports origin with the rename. facade exports none of
! the names of origin, so its user imports facade only.
! CHECK-DAG: ![[ORIGIN:[0-9]+]] = !DIModule({{.*}}name: "origin"
! CHECK-DAG: ![[FACADE:[0-9]+]] = !DIModule({{.*}}name: "facade"
! CHECK-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "orig_x", {{.*}}scope: ![[ORIGIN]],
! CHECK-DAG: ![[Y:[0-9]+]] = distinct !DIGlobalVariable(name: "orig_y", {{.*}}scope: ![[ORIGIN]],
! CHECK-DAG: ![[RUN_SP:[0-9]+]] = distinct !DISubprogram(name: "run", {{.*}}retainedNodes: ![[RUN_NODES:[0-9]+]]
! CHECK-DAG: ![[RUN_NODES]] = !{![[RUN_ORIGIN:[0-9]+]]}
! CHECK-DAG: ![[RUN_ORIGIN]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[RUN_SP]], entity: ![[ORIGIN]], {{.*}}elements: ![[RUN_RENAMES:[0-9]+]])
! CHECK-DAG: ![[RUN_RENAMES]] = !{![[RUN_REN:[0-9]+]]}
! CHECK-DAG: ![[RUN_REN]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "ren", scope: ![[RUN_SP]], entity: ![[Y]],
! CHECK-DAG: ![[CLIENT:[0-9]+]] = distinct !DISubprogram(name: "client", {{.*}}retainedNodes: ![[CLIENT_NODES:[0-9]+]]
! CHECK-DAG: ![[CLIENT_NODES]] = !{![[CLIENT_FACADE:[0-9]+]]}
! CHECK-DAG: ![[CLIENT_FACADE]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[CLIENT]], entity: ![[FACADE]],

module pa
  integer :: x = 1
  integer :: pa_y = 2
end module

module pb
  integer :: x = 3
end module

module amb
  use pa
  use pb
  private :: x
end module

subroutine amb_client
  use amb
  integer :: x
  x = 87
  block
    use amb
    print *, x, pa_y
  end block
end subroutine

! The ambiguous name is private, so amb exports neither x, and a user of amb
! declares neither. It imports pa and pb along with amb for pa_y and for the
! names that only other object files describe.
! FIR-DAG: #fir.scope<module "amb", uses = [#fir.use<"pa", [<"x" private>], #{{loc[0-9]*}}>, #fir.use<"pb", [<"x" private>], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>

! CHECK-DAG: ![[PA:[0-9]+]] = !DIModule({{.*}}name: "pa"
! CHECK-DAG: ![[PB:[0-9]+]] = !DIModule({{.*}}name: "pb"
! CHECK-DAG: ![[AMB:[0-9]+]] = !DIModule({{.*}}name: "amb"
! CHECK-DAG: ![[PA_X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMpaEx",
! CHECK-DAG: ![[PB_X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMpbEx",
! CHECK-DAG: ![[AMB_CLIENT:[0-9]+]] = distinct !DISubprogram(name: "amb_client", {{.*}}retainedNodes: ![[AMB_NODES:[0-9]+]]
! CHECK-DAG: ![[AMB_NODES]] = !{![[AMB_SP:[0-9]+]], ![[AMB_SP_PA:[0-9]+]], ![[AMB_SP_PB:[0-9]+]], ![[AMB_LB:[0-9]+]], {{.*}}}
! CHECK-DAG: ![[AMB_SP]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[AMB_CLIENT]], entity: ![[AMB]], file: !{{[0-9]+}})
! CHECK-DAG: ![[AMB_SP_PA]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[AMB_CLIENT]], entity: ![[PA]], file: !{{[0-9]+}})
! CHECK-DAG: ![[AMB_SP_PB]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[AMB_CLIENT]], entity: ![[PB]], file: !{{[0-9]+}})
! CHECK-DAG: ![[AMB_LB]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK:[0-9]+]], entity: ![[AMB]], file: !{{[0-9]+}})
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK]], entity: ![[PA]], file: !{{[0-9]+}})
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK]], entity: ![[PB]], file: !{{[0-9]+}})

module only_hidden
  use origin, only: orig_x, orig_y
  private :: orig_x
end module

module only_default
  use origin, only: orig_x
  private
end module

subroutine only_client
  use only_hidden
  use only_default
end subroutine

! An ONLY name is private by an access statement or by default. The users of
! the modules declare the public ONLY names only.
! FIR-DAG: #fir.scope<module "only_hidden", uses = [#fir.use<"origin", only [<"orig_x" private>, <"orig_y">], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>
! FIR-DAG: #fir.scope<module "only_default", uses = [#fir.use<"origin", only [<"orig_x" private>], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>

! CHECK-DAG: ![[ONLY_CLIENT:[0-9]+]] = distinct !DISubprogram(name: "only_client", {{.*}}retainedNodes: ![[ONLY_NODES:[0-9]+]]
! CHECK-DAG: ![[ONLY_NODES]] = !{![[ONLY_HIDDEN:[0-9]+]], ![[ONLY_DEFAULT:[0-9]+]], ![[ONLY_Y:[0-9]+]]}
! CHECK-DAG: ![[ONLY_HIDDEN]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[ONLY_CLIENT]], entity: ![[ONLY_HIDDEN_MOD:[0-9]+]],
! CHECK-DAG: ![[ONLY_HIDDEN_MOD]] = !DIModule({{.*}}name: "only_hidden"
! CHECK-DAG: ![[ONLY_DEFAULT]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[ONLY_CLIENT]], entity: ![[ONLY_DEFAULT_MOD:[0-9]+]],
! CHECK-DAG: ![[ONLY_DEFAULT_MOD]] = !DIModule({{.*}}name: "only_default"
! CHECK-DAG: ![[ONLY_Y]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[ONLY_CLIENT]], entity: ![[Y]],

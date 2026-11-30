! RUN: mkdir -p %t && %flang_fc1 -module-dir %t -debug-info-kind=standalone -emit-llvm %s -o - | FileCheck %s
! RUN: %flang_fc1 -module-dir %t -emit-hlfir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | FileCheck %s --check-prefix=FIR

module origin
  integer :: x
end module
module facade
  use origin, only: exported => x
end module
subroutine client
  use facade, only: local => exported
  print *, local
end subroutine

! The declared variable belongs to origin even though the client imports it
! through a different module and under a different spelling.
! FIR-DAG: #fir.scope<procedure "client", uses = [#fir.use<"facade", only [<"local" -> "exported" from "origin" named "x">], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>
! CHECK-DAG: ![[ORIGIN:[0-9]+]] = !DIModule({{.*}}name: "origin"
! CHECK-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", {{.*}}scope: ![[ORIGIN]],
! CHECK-DAG: ![[CLIENT:[0-9]+]] = distinct !DISubprogram(name: "client",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "local", scope: ![[CLIENT]], entity: ![[X]]

module names
  use origin, only: a => x, b => x
end module
subroutine show()
  use names, c => a
  print *, b, c
end subroutine

! A whole-module USE imports what a module defined in this unit re-exports,
! through the USE statements of that module. A rename of a re-export leaves
! the other binding of the same object visible.
! FIR-DAG: #fir.scope<module "names", uses = [#fir.use<"origin", only [<"a" -> "x">, <"b" -> "x">], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>
! FIR-DAG: #fir.scope<procedure "show", uses = [#fir.use<"names", [<"c" -> "a" from "origin" named "x">], #{{loc[0-9]*}}>], #{{loc[0-9]*}}>
! CHECK-DAG: ![[NAMES:[0-9]+]] = !DIModule({{.*}}name: "names"
! CHECK-DAG: ![[SHOW:[0-9]+]] = distinct !DISubprogram(name: "show", {{.*}}retainedNodes: ![[NODES:[0-9]+]]
! CHECK-DAG: ![[NODES]] = !{![[IMPORT:[0-9]+]], ![[B:[0-9]+]]}
! CHECK-DAG: ![[IMPORT]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[SHOW]], entity: ![[NAMES]], {{.*}}elements: ![[RENAMES:[0-9]+]])
! CHECK-DAG: ![[RENAMES]] = !{![[C:[0-9]+]]}
! CHECK-DAG: ![[C]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "c", scope: ![[SHOW]], entity: ![[X]],
! CHECK-DAG: ![[B]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "b", scope: ![[SHOW]], entity: ![[X]],

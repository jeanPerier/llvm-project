! RUN: %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | fir-opt --inline-all --inline --mlir-print-debuginfo -o %t.fir
! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %t.fir -o - | FileCheck %s

module numbers
  integer :: value
end module
subroutine inner()
  use numbers, only: scoped_alias => value
  call observe(scoped_alias)
end subroutine
subroutine outer()
  call inner()
end subroutine

! Both the out-of-line and the inlined procedure import the variable under
! its local name.
! CHECK: @_QMnumbersEvalue = global i32 0, !dbg ![[GVE:[0-9]+]]
! CHECK-LABEL: define void @outer_()
! CHECK: call void @observe_({{.*}}!dbg ![[LOC:[0-9]+]]
! CHECK-DAG: ![[GVE]] = !DIGlobalVariableExpression(var: ![[GV:[0-9]+]],
! CHECK-DAG: ![[GV]] = distinct !DIGlobalVariable(name: "value", linkageName: "_QMnumbersEvalue",
! CHECK-DAG: ![[AS:[0-9]+]] = distinct !DISubprogram(name: "inner", {{.*}}retainedNodes: ![[AN:[0-9]+]])
! CHECK-DAG: ![[BS:[0-9]+]] = distinct !DISubprogram(name: "inner", {{.*}}retainedNodes: ![[BN:[0-9]+]])
! CHECK-DAG: ![[AN]] = !{![[A:[0-9]+]]}
! CHECK-DAG: ![[BN]] = !{![[B:[0-9]+]]}
! CHECK-DAG: ![[A]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "scoped_alias", scope: ![[AS]], entity: ![[GV]],
! CHECK-DAG: ![[B]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "scoped_alias", scope: ![[BS]], entity: ![[GV]],
! CHECK-DAG: ![[LOC]] = !DILocation({{.*}}scope: ![[BS]], inlinedAt:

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

! Both the out-of-line and the inlined procedure have a local spelling of the
! same storage. Each scope retains exactly the view attached to that storage.
! CHECK: @_QMnumbersEvalue = global i32 0, !dbg !{{[0-9]+}}, !dbg ![[A:[0-9]+]], !dbg ![[B:[0-9]+]]
! CHECK-LABEL: define void @outer_()
! CHECK: call void @observe_({{.*}}!dbg ![[LOC:[0-9]+]]
! CHECK-DAG: ![[A]] = !DIGlobalVariableExpression(var: ![[AV:[0-9]+]],
! CHECK-DAG: ![[B]] = !DIGlobalVariableExpression(var: ![[BV:[0-9]+]],
! CHECK-DAG: ![[AV]] = distinct !DIGlobalVariable(name: "scoped_alias", scope: ![[AS:[0-9]+]],
! CHECK-DAG: ![[BV]] = distinct !DIGlobalVariable(name: "scoped_alias", scope: ![[BS:[0-9]+]],
! CHECK-DAG: ![[AS]] = distinct !DISubprogram(name: "inner", {{.*}}retainedNodes: ![[AN:[0-9]+]])
! CHECK-DAG: ![[BS]] = distinct !DISubprogram(name: "inner", {{.*}}retainedNodes: ![[BN:[0-9]+]])
! CHECK-DAG: ![[AN]] = !{![[A]]}
! CHECK-DAG: ![[BN]] = !{![[B]]}
! CHECK-DAG: ![[LOC]] = !DILocation({{.*}}scope: ![[AS]], inlinedAt:

! RUN: %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | fir-opt --inline-all --inline --mlir-print-debuginfo -o %t.fir
! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %t.fir -o - | FileCheck %s

subroutine host_proc(n)
  integer, intent(inout) :: n
  call inner_proc(n)
contains
  subroutine inner_proc(k)
    integer, intent(inout) :: k
    integer :: tmp
    tmp = k + 10
    k = tmp
  end subroutine
end subroutine

! The variables of the inlined internal procedure are described in it, at a
! position inlined in the procedure that has the code.
! CHECK-LABEL: define void @host_proc_(
! CHECK: #dbg_declare(ptr %{{.*}}, ![[N:[0-9]+]], !DIExpression(), !{{[0-9]+}})
! CHECK: #dbg_declare(ptr %{{.*}}, ![[K:[0-9]+]], !DIExpression(), ![[K_LOC:[0-9]+]])
! CHECK: #dbg_declare(ptr %{{.*}}, ![[TMP:[0-9]+]], !DIExpression(), ![[TMP_LOC:[0-9]+]])
! CHECK-DAG: ![[HOST:[0-9]+]] = distinct !DISubprogram(name: "host_proc", {{.*}}spFlags: DISPFlagDefinition, unit:
! CHECK-DAG: ![[N]] = !DILocalVariable(name: "n", arg: 1, scope: ![[HOST]],
! CHECK-DAG: ![[K]] = !DILocalVariable(name: "k", arg: 1, scope: ![[INNER:[0-9]+]],
! CHECK-DAG: ![[TMP]] = !DILocalVariable(name: "tmp", scope: ![[INNER]],
! CHECK-DAG: ![[INNER]] = distinct !DISubprogram(name: "inner_proc",
! CHECK-DAG: ![[K_LOC]] = !DILocation({{.*}}scope: ![[INNER]], inlinedAt: ![[CALL:[0-9]+]])
! CHECK-DAG: ![[TMP_LOC]] = !DILocation({{.*}}scope: ![[INNER]], inlinedAt: ![[CALL]])
! CHECK-DAG: ![[CALL]] = !DILocation(line: 6, column: 3, scope: ![[HOST]])

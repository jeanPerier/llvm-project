! RUN: %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | fir-opt --inline-all --inline --mlir-print-debuginfo -o %t.fir
! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %t.fir -o - | FileCheck %s

subroutine host_proc(n)
  integer, intent(inout) :: n
  call inner_proc(n)
contains
  subroutine inner_proc(k)
    integer, intent(inout) :: k
    integer, allocatable :: a(:)
    allocate(a(k))
    a = 1
    k = sum(a)
  end subroutine
end subroutine

! Code generation declares the allocation function with the location of the
! inlined allocation. The declaration is not described by the subprogram of
! the inlined procedure.
! CHECK: declare ptr @{{aligned_alloc|malloc}}({{.*}}){{$}}
! CHECK: define void @host_proc_(
! CHECK: #dbg_declare(ptr %{{.*}}, ![[N:[0-9]+]], !DIExpression(), !{{[0-9]+}})
! CHECK: #dbg_declare(ptr %{{.*}}, ![[A:[0-9]+]], !DIExpression(), ![[A_LOC:[0-9]+]])
! CHECK-DAG: ![[N]] = !DILocalVariable(name: "n",
! CHECK-DAG: ![[A]] = !DILocalVariable(name: "a", scope: ![[INNER:[0-9]+]],
! CHECK-DAG: ![[INNER]] = distinct !DISubprogram(name: "inner_proc",
! CHECK-DAG: ![[A_LOC]] = !DILocation({{.*}}scope: ![[INNER]], inlinedAt: ![[CALL:[0-9]+]])
! CHECK-DAG: ![[CALL]] = !DILocation(line: 6, column: 3, scope: ![[HOST:[0-9]+]])
! CHECK-DAG: ![[HOST]] = distinct !DISubprogram(name: "host_proc", linkageName: "host_proc_", scope: !{{[0-9]+}}, file:

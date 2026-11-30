! RUN: %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | FileCheck %s

! Each entry point of a procedure is a procedure scope of its own, so that the
! code inlined from an ENTRY is attributed to that entry point.
subroutine pri(a)
  integer :: a
  a = 1
  return
  entry alt(a)
  a = 2
end subroutine

subroutine caller(k)
  integer :: k
  call pri(k)
  call alt(k)
end subroutine

! CHECK-DAG: #fir.scope<procedure "pri", #{{loc[0-9]*}}>
! CHECK-DAG: #fir.scope<procedure "alt", #{{loc[0-9]*}}>

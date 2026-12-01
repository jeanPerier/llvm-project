! RUN: %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo %s -o - | fir-opt --inline-all --inline --mlir-print-debuginfo -o %t.fir
! RUN: FileCheck %s --input-file=%t.fir
! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %t.fir -o %t.ll
! RUN: FileCheck %s --input-file=%t.ll --check-prefix=LLVM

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

! LLVM-LABEL: define void @caller_(
! LLVM: store i32 1, ptr %{{.*}}, !dbg ![[PRI_LOC:[0-9]+]]
! LLVM: store i32 2, ptr %{{.*}}, !dbg ![[ALT_LOC:[0-9]+]]
! LLVM-DAG: ![[PRI_LOC]] = !DILocation(line: 10, {{.*}}scope: ![[PRI_SP:[0-9]+]], inlinedAt:
! LLVM-DAG: ![[PRI_SP]] = distinct !DISubprogram(name: "pri", {{.*}}line: 8,
! LLVM-DAG: ![[ALT_LOC]] = !DILocation(line: 13, {{.*}}scope: ![[ALT_SP:[0-9]+]], inlinedAt:
! LLVM-DAG: ![[ALT_SP]] = distinct !DISubprogram(name: "alt", {{.*}}line: 12,

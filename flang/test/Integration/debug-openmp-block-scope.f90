! RUN: %flang_fc1 -fopenmp -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

module m
  integer :: v = 77
end module

subroutine simd(a, n)
  integer :: n, a(n), i
  !$omp simd
  do i = 1,n
    block
      use m
      integer :: tmp
      tmp = a(i) + v
! CHECK-DAG: !DILocation(line: [[@LINE+1]], column: {{[0-9]+}}, scope: ![[INNER:[0-9]+]])
      a(i) = tmp
    end block
  end do
end subroutine

! The private induction variable creates an intervening lexical block.
! CHECK-DAG: ![[SIMD:[0-9]+]] = distinct !DISubprogram(name: "simd"
! CHECK-DAG: ![[LOOP:[0-9]+]] = distinct !DILexicalBlock(scope: ![[SIMD]],
! CHECK-DAG: ![[INNER]] = distinct !DILexicalBlock(scope: ![[LOOP]],
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[INNER]],
! CHECK-DAG: !DILocalVariable(name: "tmp", scope: ![[INNER]],

subroutine target(res)
  integer :: res
  !$omp target map(from:res)
  block
    use m
    integer :: saved = 42
! CHECK-DAG: !DILocation(line: [[@LINE+1]], column: {{[0-9]+}}, scope: ![[BODY:[0-9]+]])
    res = v + saved
  end block
  !$omp end target
end subroutine

! A static local is translated independently of the outlined procedure.
! CHECK-DAG: ![[TARGET:[0-9]+]] = distinct !DISubprogram(name: "__omp_offloading_{{.*}}_target__l
! CHECK-DAG: ![[BODY]] = distinct !DILexicalBlock(scope: ![[TARGET]],
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BODY]],
! CHECK-DAG: !DIGlobalVariable(name: "saved", scope: ![[BODY]],

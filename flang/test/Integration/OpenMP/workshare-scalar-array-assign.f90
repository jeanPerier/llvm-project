!===----------------------------------------------------------------------===!
! This directory can be used to add Integration tests involving multiple
! stages of the compiler (for eg. from Fortran to LLVM IR). It should not
! contain executable tests. We should only add tests here sparingly and only
! if there is no other way to test. Repeat this message in each test that is
! added to this directory and sub-directories.
!===----------------------------------------------------------------------===!

!RUN: %flang_fc1 -emit-hlfir -fopenmp -O3 %s -o - | FileCheck %s --check-prefix HLFIR
!RUN: %flang_fc1 -emit-fir -fopenmp -O3 %s -o - | FileCheck %s --check-prefix FIR
!RUN: %flang_fc1 -emit-llvm -fopenmp -debug-info-kind=standalone %s -o - | FileCheck %s --check-prefix DEBUG --implicit-check-not='name: "local_name"'

module values
  integer :: scalar
end module

subroutine sb1(a, x)
  use values, only: local_name => scalar
  integer :: a
  integer :: x(:)
  !$omp parallel workshare
  x = a
  !$omp end parallel workshare
end subroutine

! The runtime copy function is shared by all workshares of the same type.
! Only the source procedure owns the imported name.
! DEBUG: define internal void @_workshare_copy_i32(
! DEBUG: ![[PROC:[0-9]+]] = distinct !DISubprogram(name: "sb1",
! DEBUG: !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "local_name", scope: ![[PROC]],

! HLFIR:     omp.parallel {
! HLFIR:       omp.workshare {
! HLFIR:         %[[SCALAR:.*]] = fir.load %1#0 : !fir.ref<i32>
! HLFIR:         hlfir.assign %[[SCALAR]] to
! HLFIR:         omp.terminator
! HLFIR:       }
! HLFIR:       omp.terminator
! HLFIR:     } {omp.combined}

! FIR:     %[[ARRAY:.*]] = fir.rebox
! FIR:     omp.parallel {
! FIR:       %[[SCALAR_ALLOCA:.*]] = fir.alloca i32
! FIR:       omp.single copyprivate(%[[SCALAR_ALLOCA]] -> @_workshare_copy_i32 : !fir.ref<i32>) {
! FIR:         %[[SCALAR_LOAD:.*]] = fir.load %{{.*}} : !fir.ref<i32>
! FIR:         fir.store %[[SCALAR_LOAD]] to %[[SCALAR_ALLOCA]] : !fir.ref<i32>
! FIR:         omp.terminator
! FIR:       }
! FIR:       %[[SCALAR_RELOAD:.*]] = fir.load %[[SCALAR_ALLOCA]] : !fir.ref<i32>
! FIR:       %[[DIMS:.*]]:3 = fir.box_dims %[[ARRAY]], %c0 : (!fir.box<!fir.array<?xi32>>, index) -> (index, index, index)
! FIR:       omp.wsloop nowait {
! FIR:         omp.loop_nest (%arg2) : index = (%c1) to (%[[DIMS]]#1) inclusive step (%c1) {
! FIR:           fir.store %[[SCALAR_RELOAD]]
! FIR:           omp.yield
! FIR:         }
! FIR:       }
! FIR:       omp.barrier
! FIR:       omp.terminator
! FIR-NOT:   omp.combined

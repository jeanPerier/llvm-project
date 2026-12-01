! Regression test: array named constants declared directly in the intrinsic
! iso_fortran_env module (e.g. character_kinds) must be emitted as a DEFINITION
! with an initializer, not as a bodyless external declaration. Otherwise the
! reference is undefined at link time.
! See createIntrinsicModuleDefinitions in lib/Lower/Bridge.cpp.

! RUN: mkdir -p %t && cd %t && bbc -emit-hlfir -o - %s | FileCheck %s

module iso_fortran_env
  integer, parameter :: character_kinds(3) = [91, 92, 93]
end module

subroutine test_character_kinds(i, r)
  use, intrinsic :: iso_fortran_env, only: character_kinds
  integer :: i, r
  r = character_kinds(i)
end subroutine

subroutine test_user_character_kinds(i, r)
  use, non_intrinsic :: iso_fortran_env, only: character_kinds
  integer :: i, r
  r = character_kinds(i)
end subroutine

! The runtime subscripts must use different backing arrays.
! CHECK-LABEL: func.func @_QPtest_character_kinds(
! CHECK: fir.address_of(@_QM__fortran_intrinsic__iso_fortran_envECcharacter_kinds)
! CHECK-LABEL: func.func @_QPtest_user_character_kinds(
! CHECK: fir.address_of(@_QMiso_fortran_envECcharacter_kinds)
!
! The global must be DEFINED (linkonce_odr linkage + a parenthesized
! initializer), not a bodyless "fir.global @_QM...character_kinds ... constant"
! external declaration.
! CHECK-DAG: fir.global linkonce_odr @_QM__fortran_intrinsic__iso_fortran_envECcharacter_kinds({{.*}}) {{.*}}constant : !fir.array<{{[0-9]+}}xi32>
! CHECK-DAG: fir.global linkonce_odr @_QMiso_fortran_envECcharacter_kinds(dense<[91, 92, 93]>
! CHECK-NOT: fir.global @_QM__fortran_intrinsic__iso_fortran_envECcharacter_kinds {{.*}}constant

! RUN: %flang_fc1 -emit-hlfir %s -o - | FileCheck %s

! The symbol walk expands statement functions to find the module variables
! that their bodies use. Common subexpressions in the dependency graph only
! need to be visited once, even when the functions are never called.
module coefficients
  real :: scale
end module
subroutine evaluate(z)
  use coefficients
  real :: x, z
  f0(x) = x * scale
  f1(x) = x
  f2(x) = f1(x) + f0(x)
  f3(x) = f2(x) + f1(x)
  f4(x) = f3(x) + f2(x)
  f5(x) = f4(x) + f3(x)
  f6(x) = f5(x) + f4(x)
  f7(x) = f6(x) + f5(x)
  f8(x) = f7(x) + f6(x)
  f9(x) = f8(x) + f7(x)
  f10(x) = f9(x) + f8(x)
  f11(x) = f10(x) + f9(x)
  f12(x) = f11(x) + f10(x)
  f13(x) = f12(x) + f11(x)
  f14(x) = f13(x) + f12(x)
  f15(x) = f14(x) + f13(x)
  f16(x) = f15(x) + f14(x)
  f17(x) = f16(x) + f15(x)
  f18(x) = f17(x) + f16(x)
  f19(x) = f18(x) + f17(x)
  f20(x) = f19(x) + f18(x)
  f21(x) = f20(x) + f19(x)
  f22(x) = f21(x) + f20(x)
  f23(x) = f22(x) + f21(x)
  f24(x) = f23(x) + f22(x)
  f25(x) = f24(x) + f23(x)
  f26(x) = f25(x) + f24(x)
  f27(x) = f26(x) + f25(x)
  f28(x) = f27(x) + f26(x)
  f29(x) = f28(x) + f27(x)
  f30(x) = f29(x) + f28(x)
  z = f2(z)
end subroutine

! CHECK-LABEL: func.func @_QPevaluate
! CHECK: fir.address_of(@_QMcoefficientsEscale)
! CHECK: arith.mulf
! CHECK: arith.addf

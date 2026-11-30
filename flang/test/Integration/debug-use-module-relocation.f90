! REQUIRES: x86-registered-target
! RUN: split-file %s %t
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -fsyntax-only -module-dir %t %t/m.f90
! RUN: %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-obj -debug-info-kind=standalone -I %t %t/use.f90 -o %t/use.o
! RUN: llvm-readelf --symbols %t/use.o | FileCheck %s --implicit-check-not=_QMimported_storageE

! Only the run-time read needs a definition at link time. Taking a variable's
! KIND or importing it under another name must not create an undefined symbol.
! CHECK: GLOBAL DEFAULT UND _QMimported_storageEused

!--- m.f90
module imported_storage
  integer :: kind_only, renamed, used
end module

!--- use.f90
integer function f()
  use imported_storage, alias => renamed
  f = kind(kind_only) + used
end function

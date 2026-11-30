! REQUIRES: x86-registered-target
! RUN: split-file %s %t
! RUN: cd %t && %flang_fc1 -fsyntax-only -module-dir %t %t/defs.f90
! RUN: cd %t && %flang_fc1 -emit-hlfir -I %t %t/user.f90 -o - | FileCheck %s --check-prefix=FIR --implicit-check-not=fir.address_of --implicit-check-not=hlfir.declare --implicit-check-not=fir.global
! RUN: cd %t && %flang_fc1 -emit-fir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo -I %t %t/user.f90 -o %t/user.fir
! RUN: FileCheck %s --input-file=%t/user.fir --check-prefixes=FIR,DEBUG --implicit-check-not=fir.address_of --implicit-check-not=fir.declare --implicit-check-not=fir.global
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone %t/user.fir -o - | FileCheck %s --check-prefix=LLVM --implicit-check-not=@c_arr
! RUN: cd %t && %flang_fc1 -triple x86_64-unknown-linux-gnu -emit-obj -debug-info-kind=standalone -I %t %t/user.f90 -o %t/user.o
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone -I %t %t/real.f90 -o - | FileCheck %s --check-prefix=REAL
! RUN: cd %t && %flang_fc1 -emit-hlfir -I %t %t/shared.f90 -o - | FileCheck %s --check-prefix=SHARED
! RUN: llvm-readelf --symbols %t/user.o | FileCheck %s --check-prefix=OBJ --implicit-check-not=c_arr

!--- defs.f90
module values
  integer, bind(c, name="c_arr") :: x(2:5)
end module
module names
  use values, only: a => x, b => x
end module
module shared_objects
  integer, pointer :: ptr(:)
  integer :: member
  common /store/ member
end module
!--- user.f90
subroutine show()
  use names, c => a
end subroutine

!--- real.f90
subroutine read_element()
  use names, c => a
  print *, c(2)
end subroutine

!--- shared.f90
subroutine shared_storage()
  use shared_objects, only: p => ptr, m => member
end subroutine

! The two public aliases that remain accessible share one declaration. Its
! source type, bounds and binding label do not demand a link-time definition.
! FIR: func.func @_QPshow()
! DEBUG: #fir.imported_var<"c_arr", !fir.array<4xi32>, {{.*}}"values", "x", lbounds [2]
! LLVM-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "c_arr", {{.*}}type: ![[ARRAY:[0-9]+]], {{.*}}isDefinition: false)
! LLVM-DAG: ![[ARRAY]] = !DICompositeType(tag: DW_TAG_array_type, {{.*}}elements: ![[DIMS:[0-9]+]]
! LLVM-DAG: ![[DIMS]] = !{![[DIM:[0-9]+]]}
! LLVM-DAG: ![[DIM]] = !DISubrange(count: 4, lowerBound: 2)
! LLVM-DAG: ![[SHOW:[0-9]+]] = distinct !DISubprogram(name: "show",
! LLVM-DAG: distinct !DIGlobalVariable(name: "b", linkageName: "c_arr", scope: ![[SHOW]], {{.*}}type: ![[ARRAY]], {{.*}}isDefinition: false)
! LLVM-DAG: distinct !DIGlobalVariable(name: "c", linkageName: "c_arr", scope: ![[SHOW]], {{.*}}type: ![[ARRAY]], {{.*}}isDefinition: false)
! LLVM-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "c", {{.*}}entity: ![[X]],
! OBJ: show_
! REAL: @c_arr = external global
! REAL-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "c",
! REAL-DAG: distinct !DIGlobalVariable(name: "b", linkageName: "c_arr",
! SHARED-DAG: fir.address_of(@_QMshared_objectsEptr)
! SHARED-DAG: fir.address_of(@store_)

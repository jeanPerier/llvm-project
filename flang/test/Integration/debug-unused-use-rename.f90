! REQUIRES: x86-registered-target
! RUN: split-file %s %t
! RUN: cd %t && %flang_fc1 -fsyntax-only -module-dir %t %t/defs.f90
! RUN: cd %t && %flang_fc1 -emit-hlfir -I %t %t/user.f90 -o - | FileCheck %s --check-prefix=FIR
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone -I %t %t/user.f90 -o - | FileCheck %s --check-prefix=LLVM
! RUN: cd %t && %flang_fc1 -emit-hlfir -I %t %t/shared.f90 -o - | FileCheck %s --check-prefix=SHARED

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

!--- shared.f90
subroutine shared_storage()
  use shared_objects, only: p => ptr, m => member
end subroutine

! A renamed name counts as a reference even when the procedure does not use it.
! FIR-LABEL: func.func @_QPshow()
! FIR: fir.address_of(@c_arr)
! FIR: hlfir.declare {{.*}} uniq_name("c_arr")

! The rename is a child of the whole import and aliases the variable of the
! declaring module, with its bounds and binding label.
! LLVM-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "c_arr", scope: ![[VALUES:[0-9]+]], {{.*}}type: ![[ARRAY:[0-9]+]], {{.*}}isDefinition: false)
! LLVM-DAG: ![[VALUES]] = !DIModule(scope: null, name: "values", isDecl: true)
! LLVM-DAG: ![[ARRAY]] = !DICompositeType(tag: DW_TAG_array_type, {{.*}}elements: ![[DIMS:[0-9]+]]
! LLVM-DAG: ![[DIMS]] = !{![[DIM:[0-9]+]]}
! LLVM-DAG: ![[DIM]] = !DISubrange(count: 4, lowerBound: 2)
! LLVM-DAG: ![[SHOW:[0-9]+]] = distinct !DISubprogram(name: "show",
! LLVM-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[SHOW]], entity: ![[NAMES:[0-9]+]], {{.*}}elements: ![[RENAMES:[0-9]+]])
! LLVM-DAG: ![[NAMES]] = !DIModule(scope: null, name: "names", isDecl: true)
! LLVM-DAG: ![[RENAMES]] = !{![[C:[0-9]+]]}
! LLVM-DAG: ![[C]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "c", scope: ![[SHOW]], entity: ![[X]],

! Descriptors and COMMON members named in a USE statement are instantiated.
! SHARED-DAG: fir.address_of(@_QMshared_objectsEptr)
! SHARED-DAG: fir.address_of(@store_)

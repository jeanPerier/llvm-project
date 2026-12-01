! RUN: split-file %s %t
! RUN: cd %t && %flang_fc1 -fsyntax-only -module-dir %t %t/provider.f90
! RUN: cd %t && %flang_fc1 -emit-hlfir -I %t %t/client.f90 -o - | FileCheck %s --check-prefix=NODEBUG
! RUN: cd %t && %flang_fc1 -emit-hlfir -debug-info-kind=standalone -I %t %t/client.f90 -o - | FileCheck %s --check-prefix=DEBUGFIR
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone -I %t %t/client.f90 -o - | FileCheck %s

! A procedure of a module sees the names that the USE statements of its module
! make visible. The module declares the variables that these statements name,
! so that its procedures can import them without referring to them.

!--- provider.f90
module values
  integer :: x = 1, y = 2, z = 3
end module
module typed
  type :: t
    integer :: i = 1
  contains
    procedure, nopass :: hook
  end type
  type(t) :: obj
  procedure(), pointer :: pp => null()
contains
  subroutine hook()
  end subroutine
end module
module locals
  integer :: a = 42
end module

!--- client.f90
module names
  use values, only: a => x
  use values, w => z
contains
  subroutine report()
    print *, 'report'
  end subroutine
  subroutine other()
    use values, only: w => y
    print *, w
  end subroutine
end module
module more_names
  use typed, only: obj, pp
  use values, only: a => x
contains
  subroutine shadowed()
    use locals
    print *, a
  end subroutine
end module

! Without debug information, only the referenced variable is declared.
! NODEBUG-NOT: fir.global @_QMvaluesEx
! NODEBUG-NOT: fir.global @_QMvaluesEz
! NODEBUG: fir.global @_QMvaluesEy

! The declarations do not give the variables an address.
! CHECK-DAG: @_QMvaluesEx = external global i32{{$}}
! CHECK-DAG: @_QMvaluesEz = external global i32{{$}}
! CHECK-DAG: ![[VALUES:[0-9]+]] = !DIModule(scope: null, name: "values", isDecl: true)
! CHECK-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMvaluesEx", scope: ![[VALUES]],
! CHECK-DAG: ![[Y:[0-9]+]] = distinct !DIGlobalVariable(name: "y", linkageName: "_QMvaluesEy", scope: ![[VALUES]],
! CHECK-DAG: ![[Z:[0-9]+]] = distinct !DIGlobalVariable(name: "z", linkageName: "_QMvaluesEz", scope: ![[VALUES]],

! The ONLY rename becomes a rename child of the whole import.
! CHECK-DAG: ![[REPORT:[0-9]+]] = distinct !DISubprogram(name: "report", {{.*}}retainedNodes: ![[REPORT_NODES:[0-9]+]]
! CHECK-DAG: ![[REPORT_NODES]] = !{![[REPORT_VALUES:[0-9]+]]}
! CHECK-DAG: ![[REPORT_VALUES]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[REPORT]], entity: ![[VALUES]], {{.*}}elements: ![[REPORT_RENAMES:[0-9]+]])
! CHECK-DAG: ![[REPORT_RENAMES]] = !{![[REPORT_A:[0-9]+]], ![[REPORT_W:[0-9]+]]}
! CHECK-DAG: ![[REPORT_A]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "a", scope: ![[REPORT]], entity: ![[X]],
! CHECK-DAG: ![[REPORT_W]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "w", scope: ![[REPORT]], entity: ![[Z]],

! The procedure's own w hides the one of its module, whose rename is dropped.
! CHECK-DAG: ![[OTHER:[0-9]+]] = distinct !DISubprogram(name: "other", {{.*}}retainedNodes: ![[OTHER_NODES:[0-9]+]]
! CHECK-DAG: ![[OTHER_NODES]] = !{![[OTHER_W:[0-9]+]], ![[OTHER_VALUES:[0-9]+]]}
! CHECK-DAG: ![[OTHER_W]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "w", scope: ![[OTHER]], entity: ![[Y]],
! CHECK-DAG: ![[OTHER_VALUES]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[OTHER]], entity: ![[VALUES]], {{.*}}elements: ![[OTHER_RENAMES:[0-9]+]])
! CHECK-DAG: ![[OTHER_RENAMES]] = !{![[OTHER_A:[0-9]+]]}
! CHECK-DAG: ![[OTHER_A]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "a", scope: ![[OTHER]], entity: ![[X]],

! The whole USE of the procedure binds a, which hides the declaration of its
! module. The declarations of a derived type object and of a procedure pointer
! add no runtime type information.
! DEBUGFIR-NOT: fir.type_info
! DEBUGFIR-NOT: E.dt.t
! CHECK-DAG: @_QMtypedEobj = external global %_QMtypedTt{{$}}
! CHECK-DAG: @_QMtypedEpp = external global ptr{{$}}
! CHECK-DAG: ![[SHADOWED:[0-9]+]] = distinct !DISubprogram(name: "shadowed", {{.*}}retainedNodes: ![[SHADOWED_NODES:[0-9]+]]
! CHECK-DAG: ![[SHADOWED_NODES]] = !{![[SHADOWED_LOCALS:[0-9]+]], ![[SHADOWED_OBJ:[0-9]+]], ![[SHADOWED_PP:[0-9]+]]}
! CHECK-DAG: ![[SHADOWED_LOCALS]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[SHADOWED]], entity: ![[LOCALS:[0-9]+]],
! CHECK-DAG: ![[LOCALS]] = !DIModule(scope: null, name: "locals", isDecl: true)
! CHECK-DAG: ![[SHADOWED_OBJ]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[SHADOWED]], entity: ![[OBJ:[0-9]+]],
! CHECK-DAG: ![[OBJ]] = distinct !DIGlobalVariable(name: "obj", linkageName: "_QMtypedEobj",
! CHECK-DAG: ![[SHADOWED_PP]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[SHADOWED]], entity: ![[PP:[0-9]+]],
! CHECK-DAG: ![[PP]] = distinct !DIGlobalVariable(name: "pp", linkageName: "_QMtypedEpp",

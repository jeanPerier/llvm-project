! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

! Debug information gives the address of a variable defined in C only where
! the code refers to it. Otherwise the object would need the C definition.
! An import still finds the variable through its linkage name.

module bindings
  integer, bind(c, name="unused_c_var", cdefined) :: unused
  integer, bind(c, name="used_c_var", cdefined) :: used
  integer, volatile, bind(c, name="unused_c_vol", cdefined) :: unused_vol
contains
  subroutine set
    used = 1
  end subroutine
end module

subroutine show
  use bindings, only: unused, unused_vol
end subroutine

! CHECK-DAG: @used_c_var = external global i32, !dbg ![[USED:[0-9]+]]
! CHECK-DAG: @unused_c_var = external global i32{{$}}
! CHECK-DAG: @unused_c_vol = external global i32{{$}}
! CHECK-DAG: ![[USED]] = !DIGlobalVariableExpression(var: ![[USED_VAR:[0-9]+]], expr: !DIExpression())
! CHECK-DAG: ![[USED_VAR]] = distinct !DIGlobalVariable(name: "used", linkageName: "used_c_var",{{.*}} isDefinition: false)
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[SHOW:[0-9]+]], entity: ![[UNUSED_VAR:[0-9]+]], file: !{{[0-9]+}})
! CHECK-DAG: ![[SHOW]] = distinct !DISubprogram(name: "show",
! CHECK-DAG: ![[UNUSED_VAR]] = distinct !DIGlobalVariable(name: "unused", linkageName: "unused_c_var",{{.*}} isDefinition: false)

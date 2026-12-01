! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

! Debug information gives the address of a variable defined in C only where
! the code refers to it. Otherwise the object would need the C definition.

module bindings
  integer, bind(c, name="unused_c_var", cdefined) :: unused
  integer, bind(c, name="used_c_var", cdefined) :: used
contains
  subroutine set
    used = 1
  end subroutine
end module

! CHECK-DAG: @used_c_var = external global i32, !dbg ![[USED:[0-9]+]]
! CHECK-DAG: @unused_c_var = external global i32{{$}}
! CHECK-DAG: ![[USED]] = !DIGlobalVariableExpression(var: ![[USED_VAR:[0-9]+]], expr: !DIExpression())
! CHECK-DAG: ![[USED_VAR]] = distinct !DIGlobalVariable(name: "used", linkageName: "used_c_var",{{.*}} isDefinition: false)

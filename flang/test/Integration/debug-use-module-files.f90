! RUN: split-file %s %t
! RUN: cd %t && %flang_fc1 -fsyntax-only -module-dir %t %t/provider.f90
! RUN: cd %t && %flang_fc1 -emit-hlfir -debug-info-kind=standalone -mmlir --mlir-print-debuginfo -I %t -module-dir %t %t/client.f90 -o - | FileCheck %s --check-prefix=FIR
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone -I %t -module-dir %t %t/client.f90 -o - | FileCheck %s

! The scope of a module read from a module file has no USE statements, so a
! whole USE of such a module imports that module only. A whole USE of a module
! defined in the unit also imports the modules that it uses whole.

!--- provider.f90
module big
  integer :: v1 = 1, v2 = 2
end module
module chain0
  use big
end module
module chain1
  use chain0
end module
module anc
  use big
  interface
    module subroutine sp()
    end subroutine
  end interface
end module

!--- client.f90
module local_big
  integer :: u1 = 1, u2 = 2
end module
module local_chain
  use local_big
end module
subroutine s_chain
  use chain1
  print *, v1
end subroutine
subroutine s_local
  use local_chain
  print *, u1
end subroutine
submodule (anc) sanc
contains
  module subroutine sp()
    print *, v1
  end subroutine
end submodule

! FIR-DAG: #scope_mod_chain1 = #fir.scope<module "chain1", #[[UNKNOWN:loc[0-9]*]]>
! FIR-DAG: #scope_mod_anc = #fir.scope<module "anc", #[[UNKNOWN]]>
! FIR-DAG: #[[UNKNOWN]] = loc(unknown)
! FIR-DAG: #scope_mod_local_chain = #fir.scope<module "local_chain", uses = [#fir.use<"local_big", #{{loc[0-9]*}}>], #{{loc[0-9]*}}>

! CHECK-DAG: ![[C1:[0-9]+]] = !DIModule(scope: null, name: "chain1", isDecl: true)
! CHECK-DAG: ![[CHAIN:[0-9]+]] = distinct !DISubprogram(name: "s_chain", {{.*}}retainedNodes: ![[CHAIN_NODES:[0-9]+]]
! CHECK-DAG: ![[CHAIN_NODES]] = !{![[CHAIN_C1:[0-9]+]]}
! CHECK-DAG: ![[CHAIN_C1]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[CHAIN]], entity: ![[C1]],

! CHECK-DAG: ![[LBIG:[0-9]+]] = !DIModule(scope: !{{[0-9]+}}, name: "local_big",
! CHECK-DAG: ![[LCHAIN:[0-9]+]] = !DIModule(scope: !{{[0-9]+}}, name: "local_chain",
! CHECK-DAG: ![[LOCAL:[0-9]+]] = distinct !DISubprogram(name: "s_local", {{.*}}retainedNodes: ![[LOCAL_NODES:[0-9]+]]
! CHECK-DAG: ![[LOCAL_NODES]] = !{![[LOCAL_LC:[0-9]+]], ![[LOCAL_LB:[0-9]+]]}
! CHECK-DAG: ![[LOCAL_LC]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[LOCAL]], entity: ![[LCHAIN]],
! CHECK-DAG: ![[LOCAL_LB]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[LOCAL]], entity: ![[LBIG]],

! A submodule still imports its ancestor.
! CHECK-DAG: ![[ANC:[0-9]+]] = !DIModule(scope: null, name: "anc", isDecl: true)
! CHECK-DAG: ![[SANC:[0-9]+]] = !DIModule(scope: !{{[0-9]+}}, name: "anc.sanc",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[SANC]], entity: ![[ANC]],
! CHECK-DAG: distinct !DISubprogram(name: "sp", {{.*}}scope: ![[SANC]], {{.*}}unit: !{{[0-9]+}})

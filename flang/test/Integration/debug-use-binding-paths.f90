! RUN: split-file %s %t
! RUN: cd %t && %flang_fc1 -fsyntax-only -module-dir %t %t/provider.f90
! RUN: cd %t && %flang_fc1 -emit-llvm -debug-info-kind=standalone -I %t -module-dir %t %t/client.f90 -o - | FileCheck %s

!--- provider.f90
module provider
  integer :: x, other, collision
end module

!--- client.f90
module left_m
  integer :: x
end module
module mixed_m
  integer :: collision
end module
module mixed
  use mixed_m
  use provider
end module
subroutine mixed_origins()
  use mixed
end subroutine
module right_m
  integer :: x
end module
module both
  use left_m
  use right_m
end module
module diamond
  use left_m
end module
module same
  use left_m
  use diamond
end module
subroutine ambiguous_renames()
  use left_m, only: problem => x
  use provider, only: problem => other
end subroutine
subroutine nested_ambiguous()
  integer :: problem
  problem = 86
  block
    use left_m, problem => x
    use provider, problem => other
    print *, 81
  end block
  print *, problem
end subroutine
subroutine ambiguous()
  use both
end subroutine
subroutine unambiguous()
  use same
end subroutine
module first
  use provider, a => x
end module
module second
  use first, b => a
end module
subroutine renamed()
  use second
  use left_m
  print *, b, x
end subroutine
subroutine restored()
  use second
  use provider, only: x
  print *, b, x
end subroutine
module unchanged
  use provider
end module
subroutine both_paths()
  use second
  use unchanged
  print *, x, b
end subroutine

! A whole USE imports the modules that its module obtains names from by whole
! USEs. Distinct objects with the same spelling also contribute a declaration
! each. A diamond reaching the same object contributes none.
! CHECK-DAG: ![[L:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMleft_mEx", scope: ![[LM:[0-9]+]],
! CHECK-DAG: ![[R:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMright_mEx", scope: ![[RM:[0-9]+]],
! CHECK-DAG: ![[A:[0-9]+]] = distinct !DISubprogram(name: "ambiguous", {{.*}}retainedNodes: ![[AN:[0-9]+]]
! CHECK-DAG: ![[AN]] = !{!{{[0-9]+}}, ![[ALM:[0-9]+]], ![[ARM:[0-9]+]], ![[AL:[0-9]+]], ![[AR:[0-9]+]]}
! CHECK-DAG: ![[ALM]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[A]], entity: ![[LM]], file: !{{[0-9]+}})
! CHECK-DAG: ![[ARM]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[A]], entity: ![[RM]], file: !{{[0-9]+}})
! CHECK-DAG: ![[AL]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[A]], entity: ![[L]],
! CHECK-DAG: ![[AR]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[A]], entity: ![[R]],
! CHECK-DAG: ![[S:[0-9]+]] = distinct !DISubprogram(name: "unambiguous", {{.*}}retainedNodes: ![[SN:[0-9]+]]
! CHECK-DAG: ![[SN]] = !{!{{[0-9]+}}, ![[SLM:[0-9]+]], !{{[0-9]+}}}
! CHECK-DAG: ![[SLM]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[S]], entity: ![[LM]], file: !{{[0-9]+}})

! Along two re-exports, the original provider::x is ultimately renamed to b.
! Its imported_module describes that exclusion, leaving other variables of
! provider visible even without an executable reference in this unit.
! CHECK-DAG: ![[X:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMproviderEx", scope: ![[P:[0-9]+]],
! CHECK-DAG: ![[P]] = !DIModule(scope: null, name: "provider", isDecl: true)
! CHECK-DAG: ![[REN:[0-9]+]] = distinct !DISubprogram(name: "renamed",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[REN]], entity: ![[P]], {{.*}}elements: ![[EX:[0-9]+]])
! CHECK-DAG: ![[EX]] = !{![[B:[0-9]+]]}
! CHECK-DAG: ![[B]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "b", scope: ![[REN]], entity: ![[X]],

! An explicit ONLY can restore the producer spelling in addition to the alias.
! CHECK-DAG: ![[REST:[0-9]+]] = distinct !DISubprogram(name: "restored",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[REST]], entity: ![[X]],

! Another whole path to the same provider restores its original names.
! CHECK-DAG: ![[PATHS:[0-9]+]] = distinct !DISubprogram(name: "both_paths",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[PATHS]], entity: ![[P]], file: !{{[0-9]+}})

! Only the candidates that the unit describes make a name ambiguous. The other
! collision is not described here, so the import of mixed_m is enough.
! CHECK-DAG: ![[MM:[0-9]+]] = !DIModule(scope: !{{[0-9]+}}, name: "mixed_m",
! CHECK-DAG: ![[MX:[0-9]+]] = distinct !DISubprogram(name: "mixed_origins", {{.*}}retainedNodes: ![[MXN:[0-9]+]]
! CHECK-DAG: ![[MXN]] = !{!{{[0-9]+}}, ![[MXM:[0-9]+]], ![[MXP:[0-9]+]]}
! CHECK-DAG: ![[MXM]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[MX]], entity: ![[MM]], file: !{{[0-9]+}})
! CHECK-DAG: ![[MXP]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[MX]], entity: ![[P]], file: !{{[0-9]+}})

! A debugger would silently pick one of the declarations of an ambiguous
! alias, so none is declared. A rename child still hides the original name in
! the import of its module.
! CHECK-DAG: distinct !DISubprogram(name: "ambiguous_renames", {{.*}}unit: !{{[0-9]+}})
! CHECK-DAG: ![[HOST:[0-9]+]] = distinct !DISubprogram(name: "nested_ambiguous", {{.*}}retainedNodes: ![[HN:[0-9]+]]
! CHECK-DAG: ![[HN]] = !{![[HL:[0-9]+]], ![[HP:[0-9]+]]}
! CHECK-DAG: ![[BLOCK:[0-9]+]] = distinct !DILexicalBlock(scope: ![[HOST]],
! CHECK-DAG: ![[HL]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK]], entity: ![[LM]], {{.*}}elements: ![[HLR:[0-9]+]])
! CHECK-DAG: ![[HLR]] = !{![[HLP:[0-9]+]]}
! CHECK-DAG: ![[HLP]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "problem", scope: ![[BLOCK]], entity: ![[L]],
! CHECK-DAG: ![[HP]] = !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[BLOCK]], entity: ![[P]], file: !{{[0-9]+}})
! CHECK-DAG: !DILocalVariable(name: "problem", scope: ![[HOST]],

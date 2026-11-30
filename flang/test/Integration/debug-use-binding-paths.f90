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

! Distinct objects with the same spelling both contribute a declaration.
! A diamond reaching the same object contributes just one.
! CHECK-DAG: ![[L:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMleft_mEx"
! CHECK-DAG: ![[R:[0-9]+]] = distinct !DIGlobalVariable(name: "x", linkageName: "_QMright_mEx"
! CHECK-DAG: ![[A:[0-9]+]] = distinct !DISubprogram(name: "ambiguous", {{.*}}retainedNodes: ![[AN:[0-9]+]]
! CHECK-DAG: ![[AN]] = !{!{{[0-9]+}}, ![[AL:[0-9]+]], ![[AR:[0-9]+]]}
! CHECK-DAG: ![[AL]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[A]], entity: ![[L]],
! CHECK-DAG: ![[AR]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[A]], entity: ![[R]],
! CHECK-DAG: ![[S:[0-9]+]] = distinct !DISubprogram(name: "unambiguous", {{.*}}retainedNodes: ![[SN:[0-9]+]]
! CHECK-DAG: ![[SN]] = !{!{{[0-9]+}}, ![[SL:[0-9]+]]}
! CHECK-DAG: ![[SL]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[S]], entity: ![[L]],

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
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_module, scope: ![[PATHS]], entity: ![[P]], file: !{{[0-9]+}}, line: {{[0-9]+}})

! The external candidate needs a declaration even though it has no FIR global
! and its name occurs in no ONLY or rename list.
! CHECK-DAG: ![[ML:[0-9]+]] = distinct !DIGlobalVariable(name: "collision", linkageName: "_QMmixed_mEcollision"
! CHECK-DAG: ![[MF:[0-9]+]] = distinct !DIGlobalVariable(name: "collision", linkageName: "_QMproviderEcollision", {{.*}}isDefinition: false)
! CHECK-DAG: ![[MX:[0-9]+]] = distinct !DISubprogram(name: "mixed_origins",
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[MX]], entity: ![[ML]],
! CHECK-DAG: !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: ![[MX]], entity: ![[MF]],

! Neither definition of an ambiguous alias can become a unique local view.
! CHECK-DAG: ![[EA:[0-9]+]] = distinct !DISubprogram(name: "ambiguous_renames", {{.*}}retainedNodes: ![[EAN:[0-9]+]]
! CHECK-DAG: ![[EAN]] = !{![[EAL:[0-9]+]], ![[EAR:[0-9]+]], ![[MARK:[0-9]+]]}
! CHECK-DAG: ![[EAL]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "problem", scope: ![[EA]], entity: ![[L]],
! CHECK-DAG: ![[EAR]] = !DIImportedEntity(tag: DW_TAG_imported_declaration, name: "problem", scope: ![[EA]], entity: ![[PO:[0-9]+]],
! CHECK-DAG: ![[PO]] = distinct !DIGlobalVariable(name: "other", linkageName: "_QMproviderEother",
! CHECK-DAG: ![[MARK]] = !DILocalVariable(name: "problem", scope: ![[EA]], {{.*}}type: ![[AMBTYPE:[0-9]+]], flags: DIFlagArtificial)
! CHECK-DAG: ![[AMBTYPE]] = !DIBasicType(tag: DW_TAG_unspecified_type, name: "ambiguous USE association")
! CHECK-DAG: ![[HOST:[0-9]+]] = distinct !DISubprogram(name: "nested_ambiguous",
! CHECK-DAG: ![[BLOCK:[0-9]+]] = distinct !DILexicalBlock(scope: ![[HOST]],
! CHECK-DAG: !DILocalVariable(name: "problem", scope: ![[BLOCK]], {{.*}}type: ![[AMBTYPE]], flags: DIFlagArtificial)
! CHECK-DAG: !DILocalVariable(name: "problem", scope: ![[HOST]],

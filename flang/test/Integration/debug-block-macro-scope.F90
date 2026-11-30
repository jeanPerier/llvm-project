! RUN: %flang_fc1 -emit-llvm -debug-info-kind=standalone %s -o - | FileCheck %s

! Both BLOCK statements expand at the same physical file position. Their
! locals must retain separate debug identities even when their names match.
#define WORK(n) block; integer :: x; x = n; call observe(x); end block
#define TWICE WORK(1); WORK(2)
subroutine run()
  TWICE
end

! CHECK-DAG: ![[SP:[0-9]+]] = distinct !DISubprogram(name: "run"
! CHECK-DAG: !DILocalVariable(name: "x", scope: ![[A:[0-9]+]]
! CHECK-DAG: !DILocalVariable(name: "x", scope: ![[B:[0-9]+]]
! CHECK-DAG: ![[A]] = distinct !DILexicalBlock(scope: ![[SP]], file: ![[FILE:[0-9]+]], line: 8, column: 3)
! CHECK-DAG: ![[B]] = distinct !DILexicalBlock(scope: ![[SP]], file: ![[FILE]], line: 8, column: 3)

//===-- ConvertScopes.h -- Lowering of Fortran scopes -----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Coding style: https://mlir.llvm.org/getting_started/DeveloperGuide/
//
//===----------------------------------------------------------------------===//
///
/// Lowering of the Fortran scopes and USE associations that the debug
/// information describes.
///
//===----------------------------------------------------------------------===//

#ifndef FORTRAN_LOWER_CONVERTSCOPES_H
#define FORTRAN_LOWER_CONVERTSCOPES_H

#include "flang/Lower/PFTBuilder.h"
#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "mlir/IR/Location.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include <functional>

namespace mlir::func {
class FuncOp;
}

namespace Fortran::lower {
class AbstractConverter;

/// Describes the scopes of the program unit being lowered with `#fir.scope`
/// attributes. A procedure or construct scope is attached to the locations of
/// the operations it contains. Module scopes are attached to the location of
/// the MLIR module, and module variables to the globals that supply their
/// storage.
class ScopeConverter {
public:
  /// Generates the location of a source position, outside of any scope.
  using SourceLocationGenerator =
      std::function<mlir::Location(const Fortran::parser::CharBlock &)>;

  ScopeConverter(AbstractConverter &converter,
                 SourceLocationGenerator genSourceLocation)
      : converter{converter}, genSourceLocation{std::move(genSourceLocation)} {}

  /// Whether scopes are described.
  bool isEnabled() const;

  /// Describe a module defined in this unit.
  void genDefinedModuleScope(Fortran::lower::pft::ModuleLikeUnit &mod);

  /// Describe the scope of the procedure being lowered in the location of its
  /// function.
  void genProcedureScope(Fortran::lower::pft::FunctionLikeUnit &funit,
                         mlir::func::FuncOp func);

  /// Return the scope of the procedure being lowered, if any.
  fir::ScopeAttr getProcedureScope() const { return procedureScope; }

  /// Forget the scope of the procedure that has been lowered.
  void endProcedure() { procedureScope = {}; }

  /// Describe the scope of a construct, or of a branch of a construct, that
  /// starts at \p stmt.
  fir::ScopeAttr genConstructScope(const Fortran::lower::pft::Evaluation &stmt,
                                   fir::ScopeAttr parent, mlir::Location loc,
                                   llvm::ArrayRef<fir::UseAttr> uses = {});

  /// Describe a USE statement of a BLOCK construct, or return null if it makes
  /// no data object visible.
  fir::UseAttr genUseAttr(const Fortran::lower::pft::UseStmt &useStmt) {
    return genUseAttr(useStmt, /*modScope=*/nullptr,
                      /*expandedWholeUses=*/nullptr, /*namedObjects=*/nullptr);
  }

  /// Whether a module has been used or defined in this unit.
  bool hasModuleScopes() const { return !moduleScopes.empty(); }

  /// Attach the module scopes to the location of the MLIR module, and the
  /// module variables to the globals that supply their storage. This must be
  /// called after all the globals have been created.
  void attachModuleScopes();

  /// Whether types are being translated only to describe module variables.
  bool isDescribingModuleVariables() const { return describingModuleVariables; }

private:
  fir::UseAttr genUseAttr(
      const Fortran::lower::pft::UseStmt &useStmt,
      const Fortran::semantics::Scope *modScope,
      llvm::SmallPtrSetImpl<const Fortran::semantics::Scope *>
          *expandedWholeUses,
      llvm::SmallVectorImpl<const Fortran::semantics::Symbol *> *namedObjects);
  llvm::SmallVector<fir::UseAttr> genUseAttrs(
      const Fortran::lower::pft::UseStmtList &useStmts,
      const Fortran::semantics::Scope *modScope,
      llvm::SmallVectorImpl<const Fortran::semantics::Symbol *> *namedObjects =
          nullptr);
  fir::ScopeAttr getModuleScope(const Fortran::semantics::Scope &scope);
  fir::ScopeAttr genModuleScope(const Fortran::semantics::Scope &scope,
                                mlir::Location loc,
                                llvm::ArrayRef<fir::UseAttr> uses);
  void collectModuleVariables(
      const Fortran::semantics::Scope &scope, fir::ScopeAttr module,
      llvm::DenseMap<fir::GlobalOp, llvm::SmallVector<mlir::Attribute>>
          &members);
  mlir::MLIRContext &getMLIRContext();

  AbstractConverter &converter;
  SourceLocationGenerator genSourceLocation;

  /// Debug scopes of the primary entry points of procedures, and of the
  /// ENTRY statements.
  llvm::DenseMap<const Fortran::semantics::Scope *, fir::ScopeAttr>
      procedureScopes;
  llvm::DenseMap<const Fortran::lower::pft::Evaluation *, fir::ScopeAttr>
      entryScopes;

  /// A USE references one of these module descriptions by source name.
  llvm::MapVector<const Fortran::semantics::Scope *, fir::ScopeAttr>
      moduleScopes;

  /// The objects that the ONLY lists and renames of the modules defined in
  /// the unit name, declared with the descriptions of the module variables.
  llvm::SetVector<const Fortran::semantics::Symbol *> namedModuleObjects;

  /// Whether module variables are being described on their storage.
  bool describingModuleVariables = false;

  /// Debug information scope of the procedure being lowered.
  fir::ScopeAttr procedureScope;
  llvm::DenseSet<std::pair<fir::ScopeAttr, mlir::LocationAttr>>
      constructPositions;
};

} // namespace Fortran::lower

#endif // FORTRAN_LOWER_CONVERTSCOPES_H

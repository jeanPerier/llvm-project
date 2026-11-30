//===-- ConvertScopes.cpp -- Lowering of Fortran scopes -------------------===//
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

#include "flang/Lower/ConvertScopes.h"
#include "flang/Lower/AbstractConverter.h"
#include "flang/Semantics/tools.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"

/// A procedure pointer can be hidden by a generic of the same name.
static const Fortran::semantics::Symbol &
getDebugDataSymbol(const Fortran::semantics::Symbol &ultimate) {
  if (const auto *generic =
          ultimate.detailsIf<Fortran::semantics::GenericDetails>())
    if (const Fortran::semantics::Symbol *specific = generic->specific())
      return specific->GetUltimate();
  return ultimate;
}

/// Return the module that declares \p ultimate if it is a data object of a
/// module, which is what a debugger can import.
static const Fortran::semantics::Symbol *
getModuleOfDataObject(const Fortran::semantics::Symbol &ultimate) {
  if (!ultimate.has<Fortran::semantics::ObjectEntityDetails>() &&
      !(ultimate.has<Fortran::semantics::ProcEntityDetails>() &&
        Fortran::semantics::IsPointer(ultimate)))
    return nullptr;
  const Fortran::semantics::Scope &owner = ultimate.owner();
  return owner.IsModule() ? owner.symbol() : nullptr;
}

/// A local identifier and the name under which the used module makes the
/// object accessible. A re-export also names the declaring module of the
/// object, and its name there if it differs.
static fir::UseEntityAttr
genUseEntityAttr(mlir::MLIRContext *context, mlir::StringAttr usedModule,
                 llvm::StringRef local, llvm::StringRef name,
                 const Fortran::semantics::Symbol &ultimate,
                 const Fortran::semantics::Symbol &declaringModule) {
  auto getOptionalName = [&](llvm::StringRef value, llvm::StringRef implied) {
    return value == implied ? mlir::StringAttr{}
                            : mlir::StringAttr::get(context, value);
  };
  llvm::StringRef module = toStringRef(declaringModule.name());
  mlir::StringAttr from = getOptionalName(module, usedModule.getValue());
  return fir::UseEntityAttr::get(
      context, mlir::StringAttr::get(context, local),
      getOptionalName(name, local), from,
      from ? getOptionalName(toStringRef(ultimate.name()), name)
           : mlir::StringAttr{});
}

static fir::UseAttr genUseAttr(mlir::MLIRContext *context,
                               const Fortran::parser::UseStmt &useStmt,
                               mlir::StringAttr usedModule,
                               mlir::Location loc) {
  llvm::SmallVector<fir::UseEntityAttr> entities;
  auto addEntity = [&](const Fortran::parser::Name &localName,
                       const Fortran::parser::Name &useName) {
    if (!localName.symbol)
      return;
    const Fortran::semantics::Symbol &ultimate =
        getDebugDataSymbol(localName.symbol->GetUltimate());
    if (const Fortran::semantics::Symbol *module =
            getModuleOfDataObject(ultimate))
      entities.push_back(
          genUseEntityAttr(context, usedModule, toStringRef(localName.source),
                           toStringRef(useName.source), ultimate, *module));
  };
  auto addRename = [&](const Fortran::parser::Rename &rename) {
    if (const auto *names =
            std::get_if<Fortran::parser::Rename::Names>(&rename.u))
      addEntity(std::get<0>(names->t), std::get<1>(names->t));
  };
  bool only = Fortran::common::visit(
      Fortran::common::visitors{
          [&](const std::list<Fortran::parser::Rename> &renames) {
            for (const Fortran::parser::Rename &rename : renames)
              addRename(rename);
            return false;
          },
          [&](const std::list<Fortran::parser::Only> &onlys) {
            for (const Fortran::parser::Only &only : onlys)
              Fortran::common::visit(
                  Fortran::common::visitors{
                      [&](const Fortran::common::Indirection<
                          Fortran::parser::GenericSpec> &spec) {
                        if (const auto *name =
                                std::get_if<Fortran::parser::Name>(
                                    &spec.value().u))
                          addEntity(*name, *name);
                      },
                      [&](const Fortran::parser::Name &name) {
                        addEntity(name, name);
                      },
                      [&](const Fortran::parser::Rename &rename) {
                        addRename(rename);
                      }},
                  only.u);
            return true;
          }},
      useStmt.u);
  if (only && entities.empty())
    return {};
  return fir::UseAttr::get(context, usedModule, only, entities, loc);
}

namespace Fortran::lower {

mlir::MLIRContext &ScopeConverter::getMLIRContext() {
  return converter.getMLIRContext();
}

bool ScopeConverter::isEnabled() const {
  return converter.getLoweringOptions().getPreserveUseDebugInfo();
}

fir::ScopeAttr
ScopeConverter::genConstructScope(fir::ScopeAttr parent, mlir::Location loc,
                                  llvm::ArrayRef<fir::UseAttr> uses) {
  return fir::ScopeAttr::get(&getMLIRContext(), fir::ScopeKind::Construct,
                             mlir::StringAttr{}, loc, parent, uses);
}

fir::UseAttr
ScopeConverter::genUseAttr(const Fortran::lower::pft::UseStmt &useStmt) {
  const Fortran::parser::UseStmt &stmt = useStmt.statement.value();
  mlir::MLIRContext *context = &getMLIRContext();
  if (stmt.moduleName.symbol && stmt.moduleName.symbol->scope())
    getModuleScope(*stmt.moduleName.symbol->scope());
  return ::genUseAttr(
      context, stmt,
      mlir::StringAttr::get(context, toStringRef(stmt.moduleName.source)),
      genSourceLocation(useStmt.source));
}

llvm::SmallVector<fir::UseAttr>
ScopeConverter::genUseAttrs(const Fortran::lower::pft::UseStmtList &useStmts) {
  llvm::SmallVector<fir::UseAttr> uses;
  for (const Fortran::lower::pft::UseStmt *useStmt : useStmts)
    if (fir::UseAttr use = genUseAttr(*useStmt))
      uses.push_back(use);
  return uses;
}

/// Modules read from module files have the same public interface as modules
/// defined here, but no source statements in this compilation.
fir::ScopeAttr
ScopeConverter::getModuleScope(const Fortran::semantics::Scope &scope) {
  if (auto iter = moduleScopes.find(&scope); iter != moduleScopes.end())
    return iter->second;
  auto moduleScope =
      genModuleScope(scope, mlir::UnknownLoc::get(&getMLIRContext()), {});
  moduleScopes[&scope] = moduleScope;
  return moduleScope;
}

void ScopeConverter::attachModuleScopes() {
  mlir::MLIRContext *context = &getMLIRContext();
  llvm::SmallVector<mlir::Attribute> scopes;
  for (auto &[scope, module] : moduleScopes)
    scopes.push_back(module);
  mlir::ModuleOp mlirModule = converter.getModuleOp();
  mlirModule->setLoc(mlir::FusedLoc::get(
      context, {mlirModule.getLoc()}, mlir::ArrayAttr::get(context, scopes)));
}

fir::ScopeAttr
ScopeConverter::genModuleScope(const Fortran::semantics::Scope &scope,
                               mlir::Location loc,
                               llvm::ArrayRef<fir::UseAttr> uses) {
  const Fortran::semantics::Symbol &symbol = DEREF(scope.symbol());
  fir::ScopeAttr parent;
  if (const auto *details =
          symbol.detailsIf<Fortran::semantics::ModuleDetails>())
    if (const Fortran::semantics::Scope *parentScope = details->parent())
      parent = getModuleScope(*parentScope);
  // Describe the modules that declare the objects this one obtains by use
  // association.
  for (const auto &[name, sym] : scope) {
    const auto &ultimate = getDebugDataSymbol(sym->GetUltimate());
    if (&ultimate.owner() != &scope && getModuleOfDataObject(ultimate))
      getModuleScope(ultimate.owner());
  }
  mlir::MLIRContext *context = &getMLIRContext();
  return fir::ScopeAttr::get(
      context, fir::ScopeKind::Module,
      mlir::StringAttr::get(context, toStringRef(symbol.name())), loc, parent,
      uses);
}

void ScopeConverter::genDefinedModuleScope(
    Fortran::lower::pft::ModuleLikeUnit &mod) {
  const Fortran::semantics::Scope &scope = mod.getScope();
  if (!isEnabled() || !scope.symbol())
    return;
  fir::ScopeAttr moduleScope =
      genModuleScope(scope, genSourceLocation(mod.getStartingSourceLoc()),
                     genUseAttrs(mod.useStmts));
  moduleScopes[&scope] = moduleScope;
}

/// Each entry point of a procedure has its own scope, which is the identity
/// of its code when it is inlined. Contained procedures have the scope of the
/// primary entry point as host.
void ScopeConverter::genProcedureScope(
    Fortran::lower::pft::FunctionLikeUnit &funit, mlir::func::FuncOp func) {
  if (!isEnabled())
    return;
  const Fortran::semantics::Scope &scope = funit.getScope();
  const Fortran::lower::pft::Evaluation *entry = funit.getEntryEval();
  fir::ScopeAttr &cached = entry ? entryScopes[entry] : procedureScopes[&scope];
  if (!cached) {
    fir::ScopeAttr parent;
    if (auto *host =
            funit.parent.getIf<Fortran::lower::pft::FunctionLikeUnit>())
      parent = procedureScopes.lookup(&host->getScope());
    else if (scope.parent().kind() == Fortran::semantics::Scope::Kind::Module)
      parent = getModuleScope(scope.parent());
    mlir::MLIRContext *context = &getMLIRContext();
    mlir::StringAttr name;
    if (entry)
      name = mlir::StringAttr::get(
          context, toStringRef(funit.getSubprogramSymbol().name()));
    else if (const Fortran::semantics::Symbol *symbol = scope.symbol())
      name = mlir::StringAttr::get(context, toStringRef(symbol->name()));
    cached = fir::ScopeAttr::get(
        context, fir::ScopeKind::Procedure, name,
        genSourceLocation(entry ? entry->position
                                : funit.getStartingSourceLoc()),
        parent, genUseAttrs(funit.useStmts));
  }
  procedureScope = cached;
  func->setLoc(
      mlir::FusedLoc::get(&getMLIRContext(), {func.getLoc()}, procedureScope));
}

} // namespace Fortran::lower

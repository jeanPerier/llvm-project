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
#include "flang/Evaluate/tools.h"
#include "flang/Lower/AbstractConverter.h"
#include "flang/Lower/ConvertVariable.h"
#include "flang/Lower/Mangler.h"
#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Semantics/tools.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "llvm/Support/SaveAndRestore.h"

static bool isDebugDataObject(const Fortran::semantics::Symbol &symbol) {
  return symbol.has<Fortran::semantics::ObjectEntityDetails>() ||
         (symbol.has<Fortran::semantics::ProcEntityDetails>() &&
          Fortran::semantics::IsPointer(symbol));
}

/// A procedure pointer can be hidden by a generic of the same name.
static const Fortran::semantics::Symbol &
getDebugDataSymbol(const Fortran::semantics::Symbol &ultimate) {
  if (const auto *generic =
          ultimate.detailsIf<Fortran::semantics::GenericDetails>())
    if (const Fortran::semantics::Symbol *specific = generic->specific())
      return specific->GetUltimate();
  return ultimate;
}

static mlir::StringAttr
getDebugModuleNameAttr(mlir::MLIRContext *context,
                       const Fortran::semantics::Symbol &moduleSymbol) {
  return mlir::StringAttr::get(
      context, Fortran::lower::mangle::moduleName(moduleSymbol));
}

/// Return the module that declares \p ultimate if it is a data object of a
/// module, which is what a debugger can import.
static const Fortran::semantics::Symbol *
getModuleOfDataObject(const Fortran::semantics::Symbol &ultimate) {
  if (!isDebugDataObject(ultimate))
    return nullptr;
  const Fortran::semantics::Scope &owner = ultimate.owner();
  return owner.IsModule() ? owner.symbol() : nullptr;
}

/// Whether a module data object is stored in a global of its own, which a
/// declaration can name without other side effects.
static bool hasOwnStorage(const Fortran::semantics::Symbol &ultimate) {
  const auto *object =
      ultimate.detailsIf<Fortran::semantics::ObjectEntityDetails>();
  if (!object && !Fortran::semantics::IsProcedurePointer(ultimate))
    return false;
  return !(object && object->IsCoarray()) &&
         !Fortran::semantics::IsNamedConstant(ultimate) &&
         !ultimate.test(Fortran::semantics::Symbol::Flag::CrayPointee) &&
         !ultimate.test(Fortran::semantics::Symbol::Flag::AccDeclare) &&
         !ultimate.test(Fortran::semantics::Symbol::Flag::OmpDeclareTarget) &&
         !Fortran::semantics::GetCUDADataAttr(&ultimate) &&
         !Fortran::semantics::FindCommonBlockContaining(ultimate) &&
         !Fortran::semantics::FindEquivalenceSet(ultimate);
}

/// A local identifier and the name under which the used module makes the
/// object accessible. A re-export also names the declaring module of the
/// object, and its name there if it differs.
static fir::UseEntityAttr
genUseEntityAttr(mlir::MLIRContext *context, mlir::StringAttr usedModule,
                 llvm::StringRef local, llvm::StringRef name,
                 const Fortran::semantics::Symbol &ultimate,
                 const Fortran::semantics::Symbol &declaringModule,
                 bool isPrivate = false) {
  auto getOptionalName = [&](llvm::StringRef value, llvm::StringRef implied) {
    return value == implied ? mlir::StringAttr{}
                            : mlir::StringAttr::get(context, value);
  };
  mlir::StringAttr module = getDebugModuleNameAttr(context, declaringModule);
  mlir::StringAttr from = module == usedModule ? mlir::StringAttr{} : module;
  return fir::UseEntityAttr::get(
      context, mlir::StringAttr::get(context, local),
      getOptionalName(name, local), from,
      from ? getOptionalName(toStringRef(ultimate.name()), name)
           : mlir::StringAttr{},
      isPrivate);
}

/// Describe a USE statement. In a module, \p modScope is the scope of the
/// module, and \p namedObjects collects the objects of the ONLY list and the
/// renames.
static fir::UseAttr genUseAttr(
    mlir::MLIRContext *context, const Fortran::parser::UseStmt &useStmt,
    mlir::StringAttr usedModule, mlir::Location loc,
    const Fortran::semantics::Scope *modScope,
    llvm::SmallPtrSetImpl<const Fortran::semantics::Scope *> *expandedWholeUses,
    llvm::SmallVectorImpl<const Fortran::semantics::Symbol *> *namedObjects) {
  llvm::SmallVector<fir::UseEntityAttr> entities;
  auto isPrivate = [&](const Fortran::semantics::Symbol &local) {
    return modScope && local.attrs().test(Fortran::semantics::Attr::PRIVATE);
  };
  // An unrenamed ONLY name resolves to the used symbol, not to the local one
  // that holds its accessibility.
  auto isPrivateName = [&](const Fortran::parser::Name &localName) {
    if (!modScope)
      return false;
    auto iter = modScope->find(localName.source);
    return iter != modScope->end() && isPrivate(*iter->second);
  };
  auto addEntity = [&](const Fortran::parser::Name &localName,
                       const Fortran::parser::Name &useName) {
    if (!localName.symbol || !useName.symbol)
      return;
    // The local name can be ambiguous. The use-name still identifies the
    // particular object imported by this statement.
    const Fortran::semantics::Symbol &ultimate =
        getDebugDataSymbol(useName.symbol->GetUltimate());
    if (const Fortran::semantics::Symbol *module =
            getModuleOfDataObject(ultimate)) {
      if (namedObjects)
        namedObjects->push_back(&ultimate);
      entities.push_back(genUseEntityAttr(context, usedModule,
                                          toStringRef(localName.source),
                                          toStringRef(useName.source), ultimate,
                                          *module, isPrivateName(localName)));
    }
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
  const Fortran::semantics::Scope *usedScope =
      useStmt.moduleName.symbol ? useStmt.moduleName.symbol->scope() : nullptr;
  // Several statements can use the same module. Record each exception once.
  bool firstWholeUse =
      !only && usedScope &&
      (!expandedWholeUses || expandedWholeUses->insert(usedScope).second);
  // A module procedure sees every name that a whole-module USE of its module
  // makes visible, but a user of the module only sees those it exports. Name
  // the objects whose accessibility differs from the default of the module.
  bool privateByDefault = false;
  if (!only && modScope && usedScope) {
    if (const auto *modDetails =
            modScope->symbol()
                ? modScope->symbol()
                      ->detailsIf<Fortran::semantics::ModuleDetails>()
                : nullptr)
      privateByDefault = modDetails->isDefaultPrivate();
  }
  if (firstWholeUse && modScope) {
    // The objects of the used module that a local name stands for, unrenamed.
    // An ambiguous name stands for one object of each module.
    auto forUsedObjects = [&](const Fortran::semantics::Symbol &sym,
                              llvm::StringRef localName, auto callback) {
      auto visitUse = [&](const Fortran::semantics::Symbol &used) {
        if (&used.owner() == usedScope && toStringRef(used.name()) == localName)
          callback(used);
      };
      if (const auto *useDetails =
              sym.detailsIf<Fortran::semantics::UseDetails>())
        visitUse(useDetails->symbol());
      else if (const auto *ambiguous =
                   sym.detailsIf<Fortran::semantics::UseErrorDetails>())
        for (const auto &occurrence : ambiguous->occurrences())
          visitUse(*occurrence.second);
      else if (const auto *generic =
                   sym.detailsIf<Fortran::semantics::GenericDetails>())
        for (const Fortran::semantics::Symbol &u : generic->uses())
          if (const auto *useDetails =
                  u.detailsIf<Fortran::semantics::UseDetails>())
            visitUse(useDetails->symbol());
    };
    for (const auto &[name, sym] : *modScope) {
      bool symIsPrivate = isPrivate(*sym);
      if (symIsPrivate == privateByDefault)
        continue;
      llvm::StringRef localName = toStringRef(name);
      forUsedObjects(
          *sym, localName, [&](const Fortran::semantics::Symbol &used) {
            const Fortran::semantics::Symbol &ultimate =
                getDebugDataSymbol(used.GetUltimate());
            const Fortran::semantics::Symbol *module =
                getModuleOfDataObject(ultimate);
            if (!module)
              return;
            entities.push_back(genUseEntityAttr(context, usedModule, localName,
                                                localName, ultimate, *module,
                                                symIsPrivate));
          });
    }
  }
  if (only && entities.empty())
    return {};
  return fir::UseAttr::get(context, usedModule, privateByDefault, only,
                           entities, loc);
}

namespace Fortran::lower {

mlir::MLIRContext &ScopeConverter::getMLIRContext() {
  return converter.getMLIRContext();
}

bool ScopeConverter::isEnabled() const {
  return converter.getLoweringOptions().getPreserveUseDebugInfo();
}

fir::ScopeAttr
ScopeConverter::genConstructScope(const Fortran::lower::pft::Evaluation &stmt,
                                  fir::ScopeAttr parent, mlir::Location loc,
                                  llvm::ArrayRef<fir::UseAttr> uses) {
  mlir::MLIRContext *context = &getMLIRContext();
  mlir::StringAttr name;
  // A macro invocation can expand several sibling constructs at the same
  // file, line and column. The statement index tells them apart.
  if (!constructPositions.insert({parent, loc}).second)
    name = mlir::StringAttr::get(context, std::to_string(stmt.printIndex));
  return fir::ScopeAttr::get(context, fir::ScopeKind::Construct, name, loc,
                             parent, uses);
}

fir::UseAttr ScopeConverter::genUseAttr(
    const Fortran::lower::pft::UseStmt &useStmt,
    const Fortran::semantics::Scope *modScope,
    llvm::SmallPtrSetImpl<const Fortran::semantics::Scope *> *expandedWholeUses,
    llvm::SmallVectorImpl<const Fortran::semantics::Symbol *> *namedObjects) {
  const Fortran::parser::UseStmt &stmt = useStmt.statement.value();
  mlir::MLIRContext *context = &getMLIRContext();
  if (stmt.moduleName.symbol && stmt.moduleName.symbol->scope())
    getModuleScope(*stmt.moduleName.symbol->scope());
  mlir::StringAttr usedModule =
      stmt.moduleName.symbol
          ? getDebugModuleNameAttr(context, *stmt.moduleName.symbol)
          : mlir::StringAttr::get(context, toStringRef(stmt.moduleName.source));
  return ::genUseAttr(context, stmt, usedModule,
                      genSourceLocation(useStmt.source), modScope,
                      expandedWholeUses, namedObjects);
}

llvm::SmallVector<fir::UseAttr> ScopeConverter::genUseAttrs(
    const Fortran::lower::pft::UseStmtList &useStmts,
    const Fortran::semantics::Scope *modScope,
    llvm::SmallVectorImpl<const Fortran::semantics::Symbol *> *namedObjects) {
  llvm::SmallVector<fir::UseAttr> uses;
  llvm::SmallPtrSet<const Fortran::semantics::Scope *, 4> expandedWholeUses;
  for (const Fortran::lower::pft::UseStmt *useStmt : useStmts)
    if (fir::UseAttr use =
            genUseAttr(*useStmt, modScope, &expandedWholeUses, namedObjects))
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

/// Describe module objects on the global that supplies their storage. The
/// same COMMON global can hold members from more than one module.
void ScopeConverter::attachModuleScopes() {
  // The declarations and member types are only translated for debug
  // information, so they must not add runtime type information to the program.
  llvm::SaveAndRestore describing(describingModuleVariables, true);
  for (const Fortran::semantics::Symbol *object : namedModuleObjects)
    Fortran::lower::declareModuleVariable(converter, *object);
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  mlir::MLIRContext *context = &getMLIRContext();
  llvm::DenseMap<fir::GlobalOp, llvm::SmallVector<mlir::Attribute>> members;
  for (auto &[scope, module] : moduleScopes)
    collectModuleVariables(*scope, module, members);
  for (auto &[global, variables] : members)
    global.setModuleVarsAttr(builder.getArrayAttr(variables));
  llvm::SmallVector<mlir::Attribute> scopes;
  for (auto &[scope, module] : moduleScopes)
    scopes.push_back(module);
  mlir::ModuleOp mlirModule = converter.getModuleOp();
  mlirModule->setLoc(mlir::FusedLoc::get(
      context, {mlirModule.getLoc()}, mlir::ArrayAttr::get(context, scopes)));
}

void ScopeConverter::collectModuleVariables(
    const Fortran::semantics::Scope &scope, fir::ScopeAttr module,
    llvm::DenseMap<fir::GlobalOp, llvm::SmallVector<mlir::Attribute>>
        &members) {
  fir::FirOpBuilder &builder = converter.getFirOpBuilder();
  mlir::MLIRContext *context = &getMLIRContext();
  auto moduleName = builder.getStringAttr(module.getDebugModuleName());
  bool isDefined = !mlir::isa<mlir::UnknownLoc>(module.getLoc());
  // The variable after which the storage of each EQUIVALENCE'd variable is
  // named, and the offset of the variable in it.
  llvm::DenseMap<const Fortran::semantics::Symbol *,
                 std::pair<const Fortran::semantics::Symbol *, std::size_t>>
      equivalences;
  if (!scope.equivalenceSets().empty()) {
    // The list also holds the variables of the modules this one uses, whose
    // storage offsets are unrelated to the ones of this module.
    Fortran::lower::pft::VariableList vars =
        Fortran::lower::pft::getScopeVariableList(scope);
    llvm::DenseMap<std::size_t, const Fortran::semantics::Symbol *>
        storageByOffset;
    for (const Fortran::lower::pft::Variable &var : vars)
      if (var.isAggregateStore() &&
          &var.getAggregateStore().getOwningScope() == &scope)
        storageByOffset[var.getAggregateStore().getOffset()] =
            &var.getAggregateStore().getNamingSymbol();
    for (const Fortran::lower::pft::Variable &var : vars)
      if (var.isAlias() && &var.getSymbol().owner() == &scope)
        if (const Fortran::semantics::Symbol *storage =
                storageByOffset.lookup(var.getAliasOffset()))
          equivalences[&var.getSymbol()] = {storage, var.getSymbol().offset() -
                                                         var.getAliasOffset()};
  }
  for (const auto &[name, entry] : scope) {
    const Fortran::semantics::Symbol *symbol = &getDebugDataSymbol(*entry);
    if (!isDebugDataObject(*symbol) || &symbol->owner() != &scope ||
        symbol->test(Fortran::semantics::Symbol::Flag::CompilerCreated))
      continue;

    const Fortran::semantics::Symbol *storage = nullptr;
    mlir::StringAttr common;
    std::size_t offset = 0;
    if (const auto *block =
            Fortran::semantics::FindCommonBlockContaining(*symbol)) {
      common = builder.getStringAttr(toStringRef(block->name()));
      storage = block;
      offset = symbol->offset();
    } else if (auto iter = equivalences.find(&*symbol);
               iter != equivalences.end()) {
      std::tie(storage, offset) = iter->second;
    }
    std::string linkageName =
        converter.mangleName(storage ? *storage : *symbol);
    fir::GlobalOp global = builder.getNamedGlobal(linkageName);
    if (!global)
      continue;

    llvm::SmallVector<int64_t> lbounds;
    bool hasNonDefaultLbounds = false;
    if (const auto *details =
            symbol->detailsIf<Fortran::semantics::ObjectEntityDetails>();
        details && !Fortran::semantics::IsAllocatableOrObjectPointer(&*symbol))
      for (const Fortran::semantics::ShapeSpec &bounds : details->shape()) {
        std::optional<std::int64_t> lbound;
        if (const auto &explicitLbound = bounds.lbound().GetExplicit())
          lbound = Fortran::evaluate::ToInt64(*explicitLbound);
        if (!lbound) {
          hasNonDefaultLbounds = false;
          break;
        }
        hasNonDefaultLbounds |= *lbound != 1;
        lbounds.push_back(*lbound);
      }
    if (!hasNonDefaultLbounds)
      lbounds.clear();
    auto source = fir::ModuleVarAttr::get(
        context, moduleName, builder.getStringAttr(toStringRef(name)),
        symbol->attrs().test(Fortran::semantics::Attr::PRIVATE),
        storage ? converter.genType(*symbol) : mlir::Type{}, common,
        static_cast<int64_t>(offset), lbounds,
        isDefined ? genSourceLocation(symbol->name())
                  : mlir::UnknownLoc::get(context));
    members[global].push_back(source);
  }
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
  // association, so that their storage describes them too. An ambiguous name
  // stands for an object of each candidate module.
  for (const auto &[name, sym] : scope) {
    if (const auto *ambiguous =
            sym->detailsIf<Fortran::semantics::UseErrorDetails>())
      for (const auto &occurrence : ambiguous->occurrences()) {
        const auto &target =
            getDebugDataSymbol(occurrence.second->GetUltimate());
        if (getModuleOfDataObject(target))
          getModuleScope(target.owner());
      }
    const auto &ultimate = getDebugDataSymbol(sym->GetUltimate());
    if (&ultimate.owner() != &scope && getModuleOfDataObject(ultimate))
      getModuleScope(ultimate.owner());
  }
  mlir::MLIRContext *context = &getMLIRContext();
  return fir::ScopeAttr::get(context, fir::ScopeKind::Module,
                             getDebugModuleNameAttr(context, symbol), loc,
                             parent, uses);
}

void ScopeConverter::genDefinedModuleScope(
    Fortran::lower::pft::ModuleLikeUnit &mod) {
  const Fortran::semantics::Scope &scope = mod.getScope();
  if (!isEnabled() || !scope.symbol())
    return;
  llvm::SmallVector<const Fortran::semantics::Symbol *> namedObjects;
  fir::ScopeAttr moduleScope =
      genModuleScope(scope, genSourceLocation(mod.getStartingSourceLoc()),
                     genUseAttrs(mod.useStmts, &scope, &namedObjects));
  moduleScopes[&scope] = moduleScope;
  // A procedure instantiates the objects that its USE statements name. Those
  // of a module are declared, so that the debug information of the procedures
  // of the module, and of the scopes that use it, can refer to them.
  for (const Fortran::semantics::Symbol *object : namedObjects)
    if (hasOwnStorage(*object))
      namedModuleObjects.insert(object);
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
        parent, genUseAttrs(funit.useStmts, /*modScope=*/nullptr));
  }
  procedureScope = cached;
  func->setLoc(
      mlir::FusedLoc::get(&getMLIRContext(), {func.getLoc()}, procedureScope));
}

} // namespace Fortran::lower

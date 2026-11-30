//===-------------- AddDebugInfo.cpp -- add debug info --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
/// \file
/// This pass populates some debug information for the module and functions.
//===----------------------------------------------------------------------===//

#include "flang/Optimizer/Builder/FIRBuilder.h"
#include "flang/Optimizer/Dialect/CUF/Attributes/CUFAttr.h"
#include "flang/Optimizer/Dialect/FIRAttr.h"
#include "flang/Optimizer/Dialect/FIRCG/CGOps.h"
#include "flang/Optimizer/Dialect/FIRDialect.h"
#include "flang/Optimizer/Dialect/FIROps.h"
#include "flang/Optimizer/Dialect/FIROpsSupport.h"
#include "flang/Optimizer/Dialect/FIRType.h"
#include "flang/Optimizer/Dialect/Support/FIRContext.h"
#include "flang/Optimizer/Support/InternalNames.h"
#include "flang/Optimizer/Support/Utils.h"
#include "flang/Optimizer/Transforms/DebugTypeGenerator.h"
#include "flang/Optimizer/Transforms/Passes.h"
#include "flang/Support/Version.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMModuleOps.h"
#include "mlir/Dialect/OpenMP/OpenMPDialect.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/BinaryFormat/Dwarf.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/raw_ostream.h"

namespace fir {
#define GEN_PASS_DEF_ADDDEBUGINFO
#include "flang/Optimizer/Transforms/Passes.h.inc"
} // namespace fir

#define DEBUG_TYPE "flang-add-debug-info"

namespace {

class AddDebugInfoPass : public fir::impl::AddDebugInfoBase<AddDebugInfoPass> {
  void handleDeclareOp(fir::cg::XDeclareOp declOp,
                       mlir::LLVM::DIFileAttr fileAttr,
                       mlir::LLVM::DIScopeAttr scopeAttr,
                       mlir::LLVM::DISubprogramAttr spScope,
                       fir::DebugTypeGenerator &typeGen,
                       mlir::SymbolTable *symbolTable, mlir::Value dummyScope);
  void handleDeclareValueOp(fir::DeclareValueOp declOp,
                            mlir::LLVM::DIFileAttr fileAttr,
                            mlir::LLVM::DIScopeAttr scopeAttr,
                            fir::DebugTypeGenerator &typeGen,
                            mlir::SymbolTable *symbolTable,
                            mlir::Value dummyScope);

public:
  AddDebugInfoPass(fir::AddDebugInfoOptions options) : Base(options) {}
  void runOnOperation() override;

private:
  // An inliner may erase the original FuncOp. Its source scopes still occur
  // on the callee side of CallSiteLocs, including in nested inline frames.
  llvm::DenseMap<fir::ScopeAttr, mlir::LLVM::DILocalScopeAttr> inlineScopes;
  llvm::DenseSet<mlir::StringAttr> reusedRenames;
  using ScopedVariable =
      std::pair<fir::GlobalOp, mlir::LLVM::DIGlobalVariableExpressionAttr>;
  llvm::DenseMap<mlir::DistinctAttr, llvm::SmallVector<ScopedVariable>>
      pendingScopedVariables;
  void attachScopedVariables(mlir::DistinctAttr recId,
                             mlir::LLVM::DISubprogramAttr subprogram);
  void prepareInlineScopes(mlir::ModuleOp module, mlir::LLVM::DIFileAttr file,
                           mlir::LLVM::DICompileUnitAttr cu,
                           fir::DebugTypeGenerator &typeGen);
  void annotateInlineLocations(mlir::func::FuncOp func);
  llvm::StringMap<mlir::LLVM::DIModuleAttr> moduleMap;
  llvm::StringMap<mlir::LLVM::DICommonBlockAttr> commonBlockMap;
  /// Whether this module is being compiled for an OpenMP target device.
  bool isTargetDevice = false;
  // All source variables sharing the storage must be attached together.
  llvm::DenseMap<fir::GlobalOp, llvm::SmallSetVector<mlir::Attribute, 2>>
      globalToGlobalExprsMap;

  /// The modules that lowering describes, by debug name. Those that this
  /// compilation unit does not define have no location.
  llvm::StringMap<fir::ScopeAttr> moduleScopes;
  /// Fallback locations for modules defined in this unit when textual FIR
  /// round-tripping stripped module-level scope locations.
  llvm::StringMap<mlir::Location> definedModuleLocs;

  struct ModuleVariable {
    mlir::LLVM::DIGlobalVariableExpressionAttr expression;
    // Null when the expression was already attached to the global.
    fir::GlobalOp storage;
    bool isPrivate = false;
  };
  // A USE looks up a source binding. The global carrying its record supplies
  // the storage, even after a linker or an optimization has renamed it.
  llvm::DenseMap<std::pair<mlir::StringAttr, mlir::StringAttr>, ModuleVariable>
      moduleVariables;
  /// The names of the variables of each module in moduleVariables, in the
  /// order of their storage.
  llvm::DenseMap<mlir::StringAttr, llvm::SmallVector<mlir::StringAttr>>
      moduleVariableNames;
  struct ModuleBindings {
    /// A local name and the module and name of its ultimate object. Two paths
    /// to one object coalesce. Two different objects can make a name ambiguous.
    llvm::SetVector<fir::UseEntityAttr> objects;
    /// Modules whose other variables are described in a separate object file.
    /// A whole USE exposes them under their original names except for those
    /// renamed along the path. Multiple paths expose the union of their names.
    using Names = llvm::SmallSetVector<mlir::StringAttr, 4>;
    struct ExternalModule {
      Names excluded;
      mlir::LocationAttr useLoc;
    };
    llvm::MapVector<mlir::StringAttr, ExternalModule> externalModules;
  };
  llvm::DenseMap<mlir::StringAttr, ModuleBindings> moduleBindings;

  void recordModuleVariable(mlir::StringAttr module, mlir::StringAttr name,
                            ModuleVariable variable) {
    if (moduleVariables.try_emplace({module, name}, variable).second)
      moduleVariableNames[module].push_back(name);
  }
  const ModuleBindings &getModuleBindings(mlir::StringAttr module);
  void collectUseBindings(llvm::ArrayRef<fir::UseAttr> uses,
                          ModuleBindings &bindings);

  /// The imported entities of a debug scope.
  struct ImportList {
    llvm::SmallVector<mlir::Attribute> nodes;
    /// Imported declarations, by entity and local name.
    llvm::DenseSet<std::pair<mlir::Attribute, mlir::Attribute>> declarations;
  };
  void describeRenamedBindings(fir::ScopeAttr source,
                               mlir::LLVM::DIScopeAttr scope,
                               ImportList &imports,
                               const ModuleBindings *visible = nullptr);
  void describeScopedOnlyBindings(fir::ScopeAttr source,
                                  mlir::LLVM::DIScopeAttr scope,
                                  ImportList &imports);

  mlir::LLVM::DIModuleAttr createModuleAttr(const std::string &name,
                                            mlir::LLVM::DIFileAttr fileAttr,
                                            mlir::LLVM::DIScopeAttr scope);
  mlir::LLVM::DIModuleAttr
  getOrCreateModuleAttr(const std::string &name,
                        mlir::LLVM::DIFileAttr fileAttr,
                        mlir::LLVM::DIScopeAttr scope);
  llvm::SmallVector<mlir::LLVM::DINodeAttr>
  buildSubmoduleImports(llvm::ArrayRef<fir::ScopeAttr> moduleScopes,
                        mlir::LLVM::DIFileAttr fileAttr,
                        mlir::LLVM::DIScopeAttr cuAttr);
  mlir::LLVM::DICommonBlockAttr
  getOrCreateCommonBlockAttr(llvm::StringRef name,
                             mlir::LLVM::DIFileAttr fileAttr,
                             mlir::LLVM::DIScopeAttr scope, unsigned line);

  void handleGlobalOp(fir::GlobalOp glocalOp, mlir::LLVM::DIFileAttr fileAttr,
                      mlir::LLVM::DIScopeAttr scope,
                      fir::DebugTypeGenerator &typeGen,
                      fir::cg::XDeclareOp declOp);
  void handleFuncOp(mlir::func::FuncOp funcOp, mlir::LLVM::DIFileAttr fileAttr,
                    mlir::LLVM::DICompileUnitAttr cuAttr,
                    fir::DebugTypeGenerator &typeGen,
                    mlir::SymbolTable *symbolTable);
  void describeModuleVariable(fir::GlobalOp storage, fir::ModuleVarAttr source,
                              mlir::LLVM::DIFileAttr fileAttr,
                              mlir::LLVM::DICompileUnitAttr cuAttr,
                              fir::DebugTypeGenerator &typeGen,
                              fir::cg::XDeclareOp declOp = {});
  void collectModuleVariables(mlir::LLVM::DIFileAttr fileAttr,
                              mlir::LLVM::DICompileUnitAttr cuAttr,
                              fir::DebugTypeGenerator &typeGen,
                              mlir::SymbolTable &symbolTable);
  void addUseImports(fir::ScopeAttr sourceScope,
                     mlir::LLVM::DIScopeAttr diScope, bool isNestedScope,
                     ImportList &imports, mlir::LLVM::DIFileAttr fileAttr,
                     mlir::LLVM::DICompileUnitAttr cuAttr);
  bool createCommonBlockGlobal(fir::cg::XDeclareOp declOp,
                               const std::string &name,
                               mlir::LLVM::DIFileAttr fileAttr,
                               mlir::LLVM::DIScopeAttr scopeAttr,
                               fir::DebugTypeGenerator &typeGen,
                               mlir::SymbolTable *symbolTable);
  mlir::LLVM::DIModuleAttr
  getModuleAttrForVariable(llvm::StringRef name,
                           mlir::LLVM::DIFileAttr fileAttr,
                           mlir::LLVM::DIScopeAttr scope);

  template <typename Op>
  void handleLocalVariable(Op declOp, llvm::StringRef name,
                           mlir::LLVM::DIFileAttr fileAttr,
                           mlir::LLVM::DIScopeAttr scopeAttr,
                           fir::DebugTypeGenerator &typeGen,
                           mlir::Value dummyScope, mlir::Type typeToConvert,
                           fir::cg::XDeclareOp typeGenDeclOp);
};

// A submodule has no name of its own in the debug info. Like gfortran, name it
// after its ancestor module and itself, which the standard guarantees to be
// enough to tell the submodules of a program apart. Join the two with a '.', as
// gfortran does. A '.' cannot appear in a Fortran identifier, so the result can
// never collide with a module that is really called that, which matters because
// a module is looked up by this name alone.
std::string getDebugModuleName(llvm::StringRef ancestor, llvm::StringRef name) {
  if (ancestor.empty())
    return name.str();
  return (ancestor + "." + name).str();
}

// The (sub)module that owns an entity, as named in the debug info. A uniqued
// name records the whole ancestry, from the module down to the innermost
// submodule, so the first and the last of those are what we need.
std::string getDebugModuleName(llvm::ArrayRef<std::string> modules) {
  assert(!modules.empty() && "not a module entity");
  if (modules.size() == 1)
    return modules.front();
  return getDebugModuleName(modules.front(), modules.back());
}

/// Whether \p loc already carries debug information of type \c AttrT, fused
/// onto it by this pass. A location is fused for unrelated reasons too, most
/// notably one that came from an INCLUDE'd file, so what the fusion holds has
/// to be examined rather than the fusion merely detected. Each caller names
/// the attribute it would attach itself, so nothing here needs updating when
/// another kind of debug information is generated elsewhere. Only the
/// outermost fusion is examined, because that is the one this pass adds.
template <typename AttrT>
bool debugInfoIsAlreadySet(mlir::Location loc) {
  auto fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(loc);
  return fusedLoc && mlir::isa_and_present<AttrT>(fusedLoc.getMetadata());
}

// Generates the name for the artificial DISubprogram that we are going to
// generate for omp::TargetOp. Its logic is borrowed from
// getTargetEntryUniqueInfo and
// TargetRegionEntryInfo::getTargetRegionEntryFnName to generate the same name.
// But even if there was a slight mismatch, it is not a problem because this
// name is artificial and not important to debug experience.
mlir::StringAttr getTargetFunctionName(mlir::MLIRContext *context,
                                       mlir::Location Loc,
                                       llvm::StringRef parentName) {
  auto fileLoc = Loc->findInstanceOf<mlir::FileLineColLoc>();

  assert(fileLoc && "No file found from location");
  llvm::StringRef fileName = fileLoc.getFilename().getValue();

  llvm::sys::fs::UniqueID id;
  uint64_t line = fileLoc.getLine();
  size_t fileId;
  size_t deviceId;
  if (auto ec = llvm::sys::fs::getUniqueID(fileName, id)) {
    fileId = llvm::hash_value(fileName.str());
    deviceId = 0xdeadf17e;
  } else {
    fileId = id.getFile();
    deviceId = id.getDevice();
  }
  return mlir::StringAttr::get(
      context,
      std::string(llvm::formatv("__omp_offloading_{0:x-}_{1:x-}_{2}_l{3}",
                                deviceId, fileId, parentName, line)));
}

} // namespace

// Check if a name is that of a data object, which in Fortran is a variable or
// a named constant.
static bool isDataObjectName(fir::NameUniquer::NameKind kind) {
  return kind == fir::NameUniquer::NameKind::VARIABLE ||
         kind == fir::NameUniquer::NameKind::CONSTANT;
}

// Check if a name belongs to a module rather than to a procedure.
static bool isModuleLevelName(const fir::NameUniquer::DeconstructedName &name) {
  return name.procs.empty() && !name.modules.empty();
}

// Check if the storage of a variable with the given CUDA Fortran data
// attribute can be addressed by the host.
static bool isHostAddressable(cuf::DataAttributeAttr dataAttr) {
  if (!dataAttr)
    return true;
  switch (dataAttr.getValue()) {
  case cuf::DataAttribute::Constant:
  case cuf::DataAttribute::Device:
  case cuf::DataAttribute::Shared:
    return false;
  case cuf::DataAttribute::Managed:
  case cuf::DataAttribute::Pinned:
  case cuf::DataAttribute::Unified:
    return true;
  }
  llvm_unreachable("unknown CUDA Fortran data attribute");
}

// Check if the operation belongs to a procedure that is compiled for the
// device only, whose debug info is generated separately.
static bool isInDeviceOnlyProcedure(mlir::Operation *op) {
  auto funcOp = op->getParentOfType<mlir::func::FuncOp>();
  if (!funcOp)
    return false;
  auto procAttr =
      funcOp->getAttrOfType<cuf::ProcAttributeAttr>(cuf::getProcAttrName());
  if (!procAttr)
    return false;
  switch (procAttr.getValue()) {
  case cuf::ProcAttribute::Host:
  case cuf::ProcAttribute::HostDevice:
    return false;
  case cuf::ProcAttribute::Device:
  case cuf::ProcAttribute::Global:
  case cuf::ProcAttribute::GridGlobal:
    return true;
  }
  llvm_unreachable("unknown CUDA Fortran procedure attribute");
}

// The debug expressions of a global described by a previous run, including
// when another pass has wrapped the location that carries them.
static mlir::ArrayAttr getGlobalVariableExpressions(fir::GlobalOp global) {
  mlir::ArrayAttr result;
  global.getLoc()->walk([&](mlir::Location loc) {
    if (auto fused = mlir::dyn_cast<mlir::FusedLocWith<mlir::ArrayAttr>>(loc)) {
      auto array = fused.getMetadata();
      if (!array.empty() && llvm::all_of(array, [](mlir::Attribute attr) {
            return mlir::isa<mlir::LLVM::DIGlobalVariableExpressionAttr>(attr);
          })) {
        result = array;
        return mlir::WalkResult::interrupt();
      }
    }
    return mlir::WalkResult::advance();
  });
  return result;
}

static fir::GlobalOp getAddressedGlobal(fir::cg::XDeclareOp declOp,
                                        mlir::SymbolTable &symbols) {
  if (auto addr = declOp.getMemref().getDefiningOp<fir::AddrOfOp>())
    return symbols.lookup<fir::GlobalOp>(addr.getSymbol().getRootReference());
  return {};
}

static fir::GlobalOp getBackingGlobal(fir::cg::XDeclareOp declOp,
                                      mlir::SymbolTable &symbols) {
  if (fir::GlobalOp global = getAddressedGlobal(declOp, symbols))
    return global;
  mlir::Value storage = declOp.getStorage();
  if (!storage)
    return {};
  mlir::Operation *storageOp = storage.getDefiningOp();
  if (auto convertOp = mlir::dyn_cast_if_present<fir::ConvertOp>(storageOp))
    storageOp = convertOp.getValue().getDefiningOp();
  if (auto addr = mlir::dyn_cast_if_present<fir::AddrOfOp>(storageOp))
    return symbols.lookup<fir::GlobalOp>(addr.getSymbol().getRootReference());
  return {};
}

static bool describesDeclaredVariable(fir::ModuleVarAttr source,
                                      fir::cg::XDeclareOp declOp) {
  auto [kind, name] = fir::NameUniquer::deconstruct(declOp.getUniqName());
  if (!isModuleLevelName(name) || !isDataObjectName(kind) ||
      source.getName().getValue() != name.name)
    return false;
  std::string declaredModule = getDebugModuleName(name.modules);
  llvm::StringRef sourceMod = source.getModule().getValue();
  // Intrinsic named constants carry the full module name in their linkage.
  // Other objects and older FIR may use the unprefixed module name.
  return sourceMod == declaredModule ||
         (sourceMod.consume_front("__fortran_intrinsic__") &&
          sourceMod == declaredModule);
}

bool AddDebugInfoPass::createCommonBlockGlobal(
    fir::cg::XDeclareOp declOp, const std::string &name,
    mlir::LLVM::DIFileAttr fileAttr, mlir::LLVM::DIScopeAttr scopeAttr,
    fir::DebugTypeGenerator &typeGen, mlir::SymbolTable *symbolTable) {
  mlir::MLIRContext *context = &getContext();
  mlir::OpBuilder builder(context);

  std::optional<std::int64_t> offset;
  mlir::Value storage = declOp.getStorage();
  if (!storage)
    return false;

  // Extract offset from storage_offset attribute
  uint64_t storageOffset = declOp.getStorageOffset();
  if (storageOffset != 0)
    offset = static_cast<std::int64_t>(storageOffset);

  // Get the GlobalOp from the storage value.
  // The storage may be wrapped in ConvertOp, so unwrap it first.
  mlir::Operation *storageOp = storage.getDefiningOp();
  if (auto convertOp = mlir::dyn_cast_if_present<fir::ConvertOp>(storageOp))
    storageOp = convertOp.getValue().getDefiningOp();

  auto addrOfOp = mlir::dyn_cast_if_present<fir::AddrOfOp>(storageOp);
  if (!addrOfOp)
    return false;

  mlir::SymbolRefAttr sym = addrOfOp.getSymbol();
  fir::GlobalOp global =
      symbolTable->lookup<fir::GlobalOp>(sym.getRootReference());
  if (!global)
    return false;

  llvm::StringRef globalSymbol = global.getSymName();
  auto globalResult = fir::NameUniquer::deconstruct(globalSymbol);
  if (globalResult.first == fir::NameUniquer::NameKind::VARIABLE)
    return false;

  // The original name can be a FIR unique name from before external-name
  // conversion, or an ABI spelling with an appended underscore.
  llvm::StringRef commonName = globalSymbol;
  if (globalResult.first == fir::NameUniquer::NameKind::COMMON) {
    commonName = llvm::StringRef(globalResult.second.name);
    if (commonName.empty())
      commonName = Fortran::common::blankCommonObjectName;
  } else if (commonName != Fortran::common::blankCommonObjectName &&
             commonName.ends_with("_")) {
    commonName = commonName.drop_back();
  }

  // Create the debug attributes.
  unsigned line = fir::getLineFromLoc(global.getLoc());
  mlir::LLVM::DICommonBlockAttr commonBlock = getOrCreateCommonBlockAttr(
      commonName, fir::getFileAttrFromLoc(global.getLoc(), fileAttr), scopeAttr,
      line);

  mlir::LLVM::DITypeAttr diType = typeGen.convertType(
      fir::unwrapRefType(declOp.getType()), fileAttr, scopeAttr, declOp);

  line = fir::getLineFromLoc(declOp.getLoc());
  auto gvAttr = mlir::LLVM::DIGlobalVariableAttr::get(
      context, commonBlock, mlir::StringAttr::get(context, name),
      declOp.getUniqName(), fir::getFileAttrFromLoc(declOp.getLoc(), fileAttr),
      line, diType,
      /*isLocalToUnit*/ false, /*isDefinition*/ true, /* alignInBits*/ 0);

  // Create DIExpression for offset if needed
  mlir::LLVM::DIExpressionAttr expr;
  if (offset && *offset != 0) {
    llvm::SmallVector<mlir::LLVM::DIExpressionElemAttr> ops;
    ops.push_back(mlir::LLVM::DIExpressionElemAttr::get(
        context, llvm::dwarf::DW_OP_plus_uconst, *offset));
    expr = mlir::LLVM::DIExpressionAttr::get(context, ops);
  }

  auto dbgExpr = mlir::LLVM::DIGlobalVariableExpressionAttr::get(
      global.getContext(), gvAttr, expr);
  globalToGlobalExprsMap[global].insert(dbgExpr);

  return true;
}

// Create fake uses for compiler-generated internal variables that represent
// values needed by a debugger.  This prevents values from being optimized out
// such as the count and lower bound of dynamic arrays.
template <typename Op>
static void InsertFakeUseForDebugVar(mlir::OpBuilder &builder, Op declOp,
                                     mlir::Value var) {
  if (auto funcOp = declOp->template getParentOfType<mlir::func::FuncOp>()) {
    if (declOp->getBlock() == &funcOp.getBody().front()) {
      for (mlir::Block &block : funcOp.getBody()) {
        if (auto returnOp =
                mlir::dyn_cast<mlir::func::ReturnOp>(block.getTerminator())) {
          mlir::OpBuilder::InsertionGuard guard(builder);
          builder.setInsertionPoint(returnOp);
          if (!fir::getIntIfConstant(var))
            fir::FakeUseOp::create(builder, declOp.getLoc(), var);
        }
      }
    }
  }
}

static mlir::LLVM::DILocalScopeAttr getInlinedVariableScope(mlir::Location loc);

template <typename Op>
void AddDebugInfoPass::handleLocalVariable(Op declOp, llvm::StringRef name,
                                           mlir::LLVM::DIFileAttr fileAttr,
                                           mlir::LLVM::DIScopeAttr scopeAttr,
                                           fir::DebugTypeGenerator &typeGen,
                                           mlir::Value dummyScope,
                                           mlir::Type typeToConvert,
                                           fir::cg::XDeclareOp typeGenDeclOp) {
  // Exclude variables that the host cannot address.
  if (!isInDeviceOnlyProcedure(declOp) &&
      !isHostAddressable(declOp.getDataAttrAttr()))
    return;

  mlir::MLIRContext *context = &getContext();
  mlir::OpBuilder builder(context);

  // Get the dummy argument position from the explicit attribute.
  unsigned argNo = 0;
  if (declOp.getDummyScope() && (declOp.getDummyScope() == dummyScope ||
                                 getInlinedVariableScope(declOp.getLoc()))) {
    if (auto argNoOpt = declOp.getDummyArgNo()) {
      argNo = *argNoOpt;
      if (emitFakeUseForDebugVars) {
        if constexpr (std::is_same_v<Op, fir::cg::XDeclareOp>) {
          InsertFakeUseForDebugVar(builder, declOp, declOp.getMemref());
        }
      }
    }
  }

  if (argNo)
    while (auto block =
               mlir::dyn_cast<mlir::LLVM::DILexicalBlockAttr>(scopeAttr))
      scopeAttr = block.getScope();

  auto tyAttr =
      typeGen.convertType(typeToConvert, fileAttr, scopeAttr, typeGenDeclOp);

  if (emitFakeUseForDebugVars) {
    // Create fake uses for internal variables that represent count and lower
    // bound of dynamic arrays to ensure they are not optimized out. A value
    // that convertType has put in a stack slot needs none, as the debug info
    // describes the slot and nothing has to keep the value itself alive.
    if (auto arrayTy =
            mlir::dyn_cast<mlir::LLVM::DICompositeTypeAttr>(tyAttr)) {
      if (arrayTy.getTag() == llvm::dwarf::DW_TAG_array_type) {
        if constexpr (std::is_same_v<Op, fir::cg::XDeclareOp>) {
          // Count is represented as a value in the shape attribute
          for (auto val : declOp.getShape())
            if (!typeGen.hasBoundSlot(val, declOp))
              InsertFakeUseForDebugVar(builder, declOp, val);
          // Lower bound is represented as a value in the shift attribute
          for (auto val : declOp.getShift())
            if (!typeGen.hasBoundSlot(val, declOp))
              InsertFakeUseForDebugVar(builder, declOp, val);
        }
      }
    }

    // Create fake uses for the length of character arrays to ensure they
    // are not optimized out.
    if constexpr (std::is_same_v<Op, fir::cg::XDeclareOp>) {
      for (auto val : declOp.getTypeparams())
        if (!typeGen.hasBoundSlot(val, declOp))
          InsertFakeUseForDebugVar(builder, declOp, val);
    }
  }

  auto localVarAttr = mlir::LLVM::DILocalVariableAttr::get(
      context, scopeAttr, mlir::StringAttr::get(context, name),
      fir::getFileAttrFromLoc(declOp.getLoc(), fileAttr),
      fir::getLineFromLoc(declOp.getLoc()), argNo, /* alignInBits*/ 0, tyAttr,
      mlir::LLVM::DIFlags::Zero);
  declOp->setLoc(builder.getFusedLoc({declOp->getLoc()}, localVarAttr));
}

void AddDebugInfoPass::handleDeclareOp(fir::cg::XDeclareOp declOp,
                                       mlir::LLVM::DIFileAttr fileAttr,
                                       mlir::LLVM::DIScopeAttr scopeAttr,
                                       mlir::LLVM::DISubprogramAttr spScope,
                                       fir::DebugTypeGenerator &typeGen,
                                       mlir::SymbolTable *symbolTable,
                                       mlir::Value dummyScope) {
  auto result = fir::NameUniquer::deconstruct(declOp.getUniqName());

  if (!isDataObjectName(result.first))
    return;

  if (fir::GlobalOp backingGlobal = getBackingGlobal(declOp, *symbolTable)) {
    if (auto varsAttr = backingGlobal.getModuleVarsAttr()) {
      for (auto modVar : varsAttr.getAsRange<fir::ModuleVarAttr>()) {
        if (!describesDeclaredVariable(modVar, declOp))
          continue;
        ModuleVariable variable =
            moduleVariables.lookup({modVar.getModule(), modVar.getName()});
        if (variable.storage == backingGlobal) {
          globalToGlobalExprsMap[backingGlobal].insert(variable.expression);
          return;
        }
      }
    }
  }
  if (createCommonBlockGlobal(declOp, result.second.name, fileAttr, spScope,
                              typeGen, symbolTable))
    return;

  // If this DeclareOp actually represents a global then treat it as such.
  if (auto global = getAddressedGlobal(declOp, *symbolTable)) {
    if (global.getSymName() == declOp.getUniqName()) {
      handleGlobalOp(global, fileAttr, scopeAttr, typeGen, declOp);
      return;
    }
  }

  handleLocalVariable(declOp, result.second.name, fileAttr, scopeAttr, typeGen,
                      dummyScope, fir::unwrapRefType(declOp.getType()), declOp);
}

void AddDebugInfoPass::handleDeclareValueOp(fir::DeclareValueOp declOp,
                                            mlir::LLVM::DIFileAttr fileAttr,
                                            mlir::LLVM::DIScopeAttr scopeAttr,
                                            fir::DebugTypeGenerator &typeGen,
                                            mlir::SymbolTable *symbolTable,
                                            mlir::Value dummyScope) {
  auto result = fir::NameUniquer::deconstruct(declOp.getUniqName());

  if (result.first != fir::NameUniquer::NameKind::VARIABLE)
    return;

  handleLocalVariable(declOp, result.second.name, fileAttr, scopeAttr, typeGen,
                      dummyScope, declOp.getValue().getType(), nullptr);
}

mlir::LLVM::DICommonBlockAttr AddDebugInfoPass::getOrCreateCommonBlockAttr(
    llvm::StringRef name, mlir::LLVM::DIFileAttr fileAttr,
    mlir::LLVM::DIScopeAttr scope, unsigned line) {
  mlir::MLIRContext *context = &getContext();
  mlir::LLVM::DICommonBlockAttr cbAttr;
  if (auto iter{commonBlockMap.find(name)}; iter != commonBlockMap.end()) {
    cbAttr = iter->getValue();
  } else {
    cbAttr = mlir::LLVM::DICommonBlockAttr::get(
        context, scope, nullptr, mlir::StringAttr::get(context, name), fileAttr,
        line);
    commonBlockMap[name] = cbAttr;
  }
  return cbAttr;
}

// The `module` does not have a first class representation in the `FIR`. We
// extract information about it from the name of the identifiers and keep a
// map to avoid duplication.
mlir::LLVM::DIModuleAttr
AddDebugInfoPass::createModuleAttr(const std::string &name,
                                   mlir::LLVM::DIFileAttr fileAttr,
                                   mlir::LLVM::DIScopeAttr scope) {
  mlir::MLIRContext *context = &getContext();
  unsigned line = 0;
  mlir::Location definedLoc = mlir::UnknownLoc::get(context);
  if (auto iter = moduleScopes.find(name); iter != moduleScopes.end())
    definedLoc = iter->second.getLoc();
  else if (auto locIter = definedModuleLocs.find(name);
           locIter != definedModuleLocs.end())
    definedLoc = locIter->second;
  bool decl = mlir::isa<mlir::UnknownLoc>(definedLoc);
  // The location of a module defined here is that of its MODULE statement.
  if (!decl) {
    line = fir::getLineFromLoc(definedLoc);
    fileAttr = fir::getFileAttrFromLoc(definedLoc, fileAttr);
  }

  // When decl is true, it means that module is only being used in this
  // compilation unit and it is defined elsewhere. But if the file/line/scope
  // fields are valid, the module is not merged with its definition and is
  // considered different. So we only set those fields when decl is false.
  return mlir::LLVM::DIModuleAttr::get(
      context, decl ? nullptr : fileAttr, decl ? nullptr : scope,
      mlir::StringAttr::get(context, name),
      /* configMacros */ mlir::StringAttr(),
      /* includePath */ mlir::StringAttr(),
      /* apinotes */ mlir::StringAttr(), decl ? 0 : line, decl);
}

mlir::LLVM::DIModuleAttr
AddDebugInfoPass::getOrCreateModuleAttr(const std::string &name,
                                        mlir::LLVM::DIFileAttr fileAttr,
                                        mlir::LLVM::DIScopeAttr scope) {
  if (auto iter{moduleMap.find(name)}; iter != moduleMap.end())
    return iter->getValue();
  mlir::LLVM::DIModuleAttr modAttr = createModuleAttr(name, fileAttr, scope);
  moduleMap[name] = modAttr;
  return modAttr;
}

/// Return the ModuleAttr of the debug module \p name, for a variable that is
/// described in \p scope.
mlir::LLVM::DIModuleAttr
AddDebugInfoPass::getModuleAttrForVariable(llvm::StringRef name,
                                           mlir::LLVM::DIFileAttr fileAttr,
                                           mlir::LLVM::DIScopeAttr scope) {
  // DWARF5 says following about the fortran modules:
  // A Fortran 90 module may also be represented by a module entry
  // (but no declaration attribute is warranted because Fortran has no concept
  // of a corresponding module body).
  // But in practice, compilers use declaration attribute with a module in cases
  // where module was defined in another source file (only being used in this
  // one). Whether that is the case here is settled by getOrCreateModuleAttr.
  mlir::LLVM::DISubprogramAttr sp =
      mlir::dyn_cast_if_present<mlir::LLVM::DISubprogramAttr>(scope);
  // Modules are generated at compile unit scope
  if (sp)
    scope = sp.getCompileUnit();

  return getOrCreateModuleAttr(name.str(), fileAttr, scope);
}

void AddDebugInfoPass::handleGlobalOp(fir::GlobalOp globalOp,
                                      mlir::LLVM::DIFileAttr fileAttr,
                                      mlir::LLVM::DIScopeAttr scope,
                                      fir::DebugTypeGenerator &typeGen,
                                      fir::cg::XDeclareOp declOp) {
  // A global is described by an array of DIGlobalVariableExpressionAttr.
  if (getGlobalVariableExpressions(globalOp) || globalOp.getModuleVarsAttr())
    return;
  mlir::MLIRContext *context = &getContext();
  mlir::OpBuilder builder(context);

  auto result = fir::NameUniquer::deconstruct(globalOp.getSymName());
  std::string moduleName;
  if (isModuleLevelName(result.second))
    moduleName = getDebugModuleName(result.second.modules);
  switch (result.first) {
  case fir::NameUniquer::NameKind::VARIABLE:
    break;
  case fir::NameUniquer::NameKind::CONSTANT:
    // A constant local to a procedure is described while walking that
    // procedure, where `scope` is its DISubprogramAttr. Reaching here with any
    // other scope means the procedure is not in the IR, typically because it
    // was never called and got removed while its constant survived. There is
    // no procedure to attach the constant to, and describing it at compile
    // unit scope would wrongly make it visible everywhere.
    if (moduleName.empty() && !mlir::isa<mlir::LLVM::DISubprogramAttr>(scope))
      return;
    // Don't describe a constant for which we only have a declaration. It could
    // leave an unresolved symbol in the debug information.
    if (!globalOp.isInitialized())
      return;
    break;
  default:
    return;
  }

  if (fir::NameUniquer::isSpecialSymbol(result.second.name))
    return;

  unsigned line = fir::getLineFromLoc(globalOp.getLoc());
  if (!moduleName.empty())
    scope = getModuleAttrForVariable(moduleName, fileAttr, scope);

  // An entity with internal linkage, such as a constant or a SAVE variable
  // declared inside a procedure, is not visible outside this compilation unit.
  // It also needs no linkage name because there is no external symbol for a
  // debugger to match it against.
  const bool isLocalToUnit =
      globalOp.getLinkage() == fir::LinkageEnum::Internal;
  mlir::StringAttr linkageName =
      isLocalToUnit ? mlir::StringAttr()
                    : mlir::StringAttr::get(context, globalOp.getName());

  mlir::LLVM::DITypeAttr diType =
      typeGen.convertType(globalOp.getType(), fileAttr, scope, declOp);
  auto gvAttr = mlir::LLVM::DIGlobalVariableAttr::get(
      context, scope, mlir::StringAttr::get(context, result.second.name),
      linkageName, fir::getFileAttrFromLoc(globalOp.getLoc(), fileAttr), line,
      diType, isLocalToUnit,
      /*isDefinition*/ globalOp.isInitialized(), /* alignInBits*/ 0);
  auto dbgExpr = mlir::LLVM::DIGlobalVariableExpressionAttr::get(
      globalOp.getContext(), gvAttr, nullptr);
  if (!moduleName.empty())
    recordModuleVariable(builder.getStringAttr(moduleName), gvAttr.getName(),
                         {dbgExpr, {}});
  auto arrayAttr = mlir::ArrayAttr::get(context, {dbgExpr});
  globalOp->setLoc(builder.getFusedLoc({globalOp.getLoc()}, arrayAttr));
}

static mlir::LLVM::DISubprogramAttr
getScope(mlir::Operation *op, mlir::LLVM::DISubprogramAttr defaultScope) {
  if (auto tOp = op->getParentOfType<mlir::omp::TargetOp>()) {
    if (auto fusedLoc = llvm::dyn_cast<mlir::FusedLoc>(tOp.getLoc())) {
      if (auto sp = llvm::dyn_cast<mlir::LLVM::DISubprogramAttr>(
              fusedLoc.getMetadata()))
        return sp;
    }
  }
  return defaultScope;
}

static bool hasDebugScope(mlir::Location loc) {
  auto fusedLoc = llvm::dyn_cast<mlir::FusedLoc>(loc);
  return fusedLoc && llvm::isa_and_nonnull<mlir::LLVM::DILocalScopeAttr>(
                         fusedLoc.getMetadata());
}

/// Return the lexical scope that lowering fused into \p loc, if any. Inlined
/// code is in the scope of its call.
static fir::ScopeAttr getLexicalScope(mlir::Location loc) {
  fir::ScopeAttr lexicalScope;
  loc->walk([&](mlir::Location subLoc) {
    if (auto callSiteLoc = mlir::dyn_cast<mlir::CallSiteLoc>(subLoc)) {
      lexicalScope = getLexicalScope(callSiteLoc.getCaller());
      return mlir::WalkResult::interrupt();
    }
    if (auto fusedLoc = mlir::dyn_cast<mlir::FusedLoc>(subLoc))
      if (auto scope =
              mlir::dyn_cast_if_present<fir::ScopeAttr>(fusedLoc.getMetadata());
          scope && scope.isConstruct())
        lexicalScope = scope;
    return lexicalScope ? mlir::WalkResult::interrupt()
                        : mlir::WalkResult::advance();
  });
  return lexicalScope;
}

/// Return the scope of the procedure that lowering fused into the location of
/// \p funcOp, if any. A declaration may have the location of a call instead.
static fir::ScopeAttr getProcedureScope(mlir::func::FuncOp funcOp) {
  if (funcOp.isExternal())
    return {};
  if (auto fusedLoc =
          funcOp.getLoc()->findInstanceOf<mlir::FusedLocWith<fir::ScopeAttr>>())
    if (fusedLoc.getMetadata().isProcedure())
      return fusedLoc.getMetadata();
  return {};
}

/// Scope of the original instruction in one inline frame. CallSiteLoc keeps
/// the caller in a separate location.
static fir::ScopeAttr getFrameSourceScope(mlir::Location loc) {
  fir::ScopeAttr frame;
  auto walk = loc->walk([&](mlir::Location part) {
    fir::ScopeAttr scope;
    if (auto fused = mlir::dyn_cast<mlir::FusedLocWith<fir::ScopeAttr>>(part))
      scope = fused.getMetadata();
    else if (auto call = mlir::dyn_cast<mlir::CallSiteLoc>(part))
      scope = getFrameSourceScope(call.getCaller());
    else
      return mlir::WalkResult::advance();
    // An operation may combine multiple source locations. Attribute it to a
    // frame only when the locations agree on the scope.
    if (scope && frame && scope != frame)
      return mlir::WalkResult::interrupt();
    if (scope)
      frame = scope;
    return mlir::WalkResult::skip();
  });
  return walk.wasInterrupted() ? fir::ScopeAttr{} : frame;
}

/// An inlined declaration belongs to the same frame as its debug intrinsic.
/// Ignore frames whose callee has no source scope, as LLVM translation does.
static mlir::LLVM::DILocalScopeAttr
getInlinedVariableScope(mlir::Location loc) {
  while (auto call = loc->findInstanceOf<mlir::CallSiteLoc>()) {
    if (auto fused =
            call.getCallee()
                ->findInstanceOf<
                    mlir::FusedLocWith<mlir::LLVM::DILocalScopeAttr>>())
      return fused.getMetadata();
    loc = call.getCaller();
  }
  return {};
}

static mlir::LLVM::DISubroutineTypeAttr
getSubroutineType(mlir::func::FuncOp func, fir::DebugTypeGenerator &typeGen,
                  mlir::LLVM::DIFileAttr file, mlir::LLVM::DICompileUnitAttr cu,
                  bool emitTypes) {
  llvm::SmallVector<mlir::LLVM::DITypeAttr> types;
  auto *context = file.getContext();
  if (func && emitTypes) {
    for (auto result : func.getResultTypes())
      types.push_back(typeGen.convertType(result, file, cu, nullptr));
    if (types.empty())
      types.push_back(mlir::LLVM::DINullTypeAttr::get(context));
    for (auto arg : func.getArgumentTypes())
      types.push_back(
          typeGen.convertType(fir::unwrapRefType(arg), file, cu, nullptr));
  }
  unsigned cc = func && func.getName() == fir::NameUniquer::doProgramEntry()
                    ? llvm::dwarf::DW_CC_program
                    : llvm::dwarf::DW_CC_normal;
  return mlir::LLVM::DISubroutineTypeAttr::get(context, cc, types);
}

void AddDebugInfoPass::prepareInlineScopes(mlir::ModuleOp module,
                                           mlir::LLVM::DIFileAttr file,
                                           mlir::LLVM::DICompileUnitAttr cu,
                                           fir::DebugTypeGenerator &typeGen) {
  // Collect all surviving constructs before building the immutable retained
  // import list for each abstract subprogram. Visit lexical parents first.
  llvm::MapVector<fir::ScopeAttr, llvm::SmallVector<fir::ScopeAttr>> procedures;
  llvm::DenseSet<fir::ScopeAttr> seen;
  auto record = [&](auto &record, fir::ScopeAttr scope) -> void {
    if (!scope || scope.isModule() || !seen.insert(scope).second)
      return;
    record(record, scope.getParent());
    if (scope.isProcedure()) {
      procedures[scope];
      return;
    }
    auto proc = scope.getParent();
    while (proc && proc.isConstruct())
      proc = proc.getParent();
    if (proc && proc.isProcedure())
      procedures[proc].push_back(scope);
  };
  llvm::DenseSet<mlir::Location> locations;
  llvm::DenseMap<fir::ScopeAttr, mlir::func::FuncOp> definitions;
  // GDB can also conflate equally named imports in separate procedures even
  // when both procedures have an out-of-line body.
  using SourceObject = std::pair<mlir::StringAttr, mlir::StringAttr>;
  struct Rename {
    fir::ScopeAttr procedure;
    SourceObject object;
    bool multipleProcedures = false;
    bool multipleObjects = false;
  };
  llvm::DenseMap<mlir::StringAttr, Rename> firstRename;
  llvm::DenseSet<fir::ScopeAttr> visitedBindings;
  auto recordRenames = [&](fir::ScopeAttr scope) {
    if (debugLevel != mlir::LLVM::DIEmissionKind::Full || scope.isModule() ||
        !visitedBindings.insert(scope).second)
      return;
    auto proc = scope;
    while (proc && proc.isConstruct())
      proc = proc.getParent();
    for (fir::UseAttr use : scope.getUses())
      for (fir::UseEntityAttr entity : use.getEntities()) {
        if (!use.getOnly() || !entity.getName())
          continue;
        auto name = entity.getLocalName();
        SourceObject object{use.getEntityModule(entity),
                            use.getEntityName(entity)};
        auto [it, inserted] =
            firstRename.try_emplace(name, Rename{proc, object});
        auto &seen = it->second;
        seen.multipleProcedures |= seen.procedure != proc;
        seen.multipleObjects |= seen.object != object;
        if (seen.multipleProcedures && seen.multipleObjects)
          reusedRenames.insert(name);
      }
  };
  module.walk([&](mlir::Operation *op) {
    if (auto func = mlir::dyn_cast<mlir::func::FuncOp>(op))
      if (auto source = getProcedureScope(func))
        definitions.try_emplace(source, func);
    if (locations.contains(op->getLoc()))
      return;
    op->getLoc()->walk([&](mlir::Location loc) {
      if (!locations.insert(loc).second)
        return mlir::WalkResult::skip();
      if (auto call = mlir::dyn_cast<mlir::CallSiteLoc>(loc))
        record(record, getFrameSourceScope(call.getCallee()));
      if (auto fused = mlir::dyn_cast<mlir::FusedLocWith<fir::ScopeAttr>>(loc))
        recordRenames(fused.getMetadata());
      return mlir::WalkResult::advance();
    });
  });

  auto *context = &getContext();
  auto distinct = [&] {
    return mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
  };
  for (const auto &[proc, constructs] : procedures) {
    auto procFile = fir::getFileAttrFromLoc(proc.getLoc(), file);
    unsigned line = fir::getLineFromLoc(proc.getLoc());
    mlir::LLVM::DIScopeAttr parent = procFile;
    if (auto host = proc.getParent())
      parent = host.isModule()
                   ? mlir::LLVM::DIScopeAttr(getOrCreateModuleAttr(
                         host.getDebugModuleName(), file, cu))
                   : mlir::LLVM::DIScopeAttr(inlineScopes.lookup(host));
    auto recId = distinct();
    auto self = mlir::cast<mlir::LLVM::DISubprogramAttr>(
        mlir::LLVM::DISubprogramAttr::getRecSelf(recId));
    llvm::SmallVector<mlir::Attribute> retained;
    llvm::SmallVector<mlir::DistinctAttr> blockIds;
    auto addImports = [&](fir::ScopeAttr source,
                          mlir::LLVM::DILocalScopeAttr scope) {
      if (debugLevel != mlir::LLVM::DIEmissionKind::Full)
        return;
      ImportList imports;
      bool nested = source.isConstruct() ||
                    (source.getParent() && source.getParent().isProcedure());
      addUseImports(source, scope, nested, imports, file, cu);
      llvm::append_range(retained, imports.nodes);
    };
    auto makeBlock = [&](fir::ScopeAttr source, mlir::DistinctAttr id) {
      mlir::Location loc = source.getLoc();
      auto pos = loc->findInstanceOf<mlir::FileLineColLoc>();
      return mlir::LLVM::DILexicalBlockAttr::get(
          context, inlineScopes.lookup(source.getParent()),
          fir::getFileAttrFromLoc(loc, file), pos ? pos.getLine() : 0,
          pos ? pos.getColumn() : 0, id);
    };
    inlineScopes[proc] = self;
    addImports(proc, self);
    for (fir::ScopeAttr block : constructs) {
      auto scope = makeBlock(block, blockIds.emplace_back(distinct()));
      inlineScopes[block] = scope;
      addImports(block, scope);
    }
    // FIR may no longer have a function type for a deleted callee. Its
    // Fortran identity, declaration position and visibility survive in FIR.
    auto definition = definitions.lookup(proc);
    auto type =
        getSubroutineType(definition, typeGen, file, cu,
                          debugLevel == mlir::LLVM::DIEmissionKind::Full);
    auto flags = mlir::LLVM::DISubprogramFlags::Definition;
    if (isOptimized)
      flags = flags | mlir::LLVM::DISubprogramFlags::Optimized;
    inlineScopes[proc] = mlir::LLVM::DISubprogramAttr::get(
        context, retained.empty() ? mlir::DistinctAttr{} : recId, false,
        distinct(), cu, parent, proc.getName(),
        definition ? definition.getSymNameAttr() : mlir::StringAttr{}, procFile,
        line, line, flags, type, retained, {});
    attachScopedVariables(
        recId, mlir::cast<mlir::LLVM::DISubprogramAttr>(inlineScopes[proc]));
    // Outside retainedNodes the complete subprogram must be reachable, even
    // if translation encounters an inlined variable before its instructions.
    for (auto [block, id] : llvm::zip_equal(constructs, blockIds))
      inlineScopes[block] = makeBlock(block, id);
  }
}

void AddDebugInfoPass::annotateInlineLocations(mlir::func::FuncOp func) {
  if (inlineScopes.empty())
    return;
  mlir::AttrTypeReplacer replacer;
  // A scope attribute may itself contain source locations. Only rewrite the
  // locations along executable call chains.
  replacer.addReplacement(
      [](mlir::Attribute attr)
          -> std::optional<std::pair<mlir::Attribute, mlir::WalkResult>> {
        if (!mlir::isa<mlir::LocationAttr>(attr))
          return std::make_pair(attr, mlir::WalkResult::skip());
        return std::nullopt;
      });
  replacer.addReplacement([&](mlir::CallSiteLoc call) {
    auto callee =
        mlir::cast<mlir::LocationAttr>(replacer.replace(call.getCallee()));
    auto caller =
        mlir::cast<mlir::LocationAttr>(replacer.replace(call.getCaller()));
    if (auto scope = inlineScopes.lookup(getFrameSourceScope(call.getCallee())))
      callee = mlir::FusedLoc::get(&getContext(), {callee}, scope);
    return std::make_pair(mlir::CallSiteLoc::get(callee, caller),
                          mlir::WalkResult::skip());
  });
  func.getBody().walk([&](mlir::Operation *op) {
    op->setLoc(mlir::cast<mlir::LocationAttr>(replacer.replace(op->getLoc())));
  });
}

/// Return the name of a declared entity, ignoring the BLOCK construct that
/// declares it, so that a name declared again in a BLOCK can be recognized.
static std::string getNameInProcedure(llvm::StringRef uniqName) {
  auto [kind, name] = fir::NameUniquer::deconstruct(uniqName);
  if (name.procs.empty() && name.modules.empty())
    return uniqName.str();
  return llvm::join(name.modules, ".") + ":" + llvm::join(name.procs, ".") +
         ":" + name.name;
}

namespace {
/// Puts the operations of each lexical scope in a set, and of each region in a
/// set, in a lexical block, nested in the lexical block of any enclosing one.
class LexicalBlockBuilder {
public:
  LexicalBlockBuilder(mlir::MLIRContext *context,
                      mlir::LLVM::DIFileAttr fileAttr)
      : fileAttr(fileAttr), builder(context) {}

  bool empty() const { return lexicalScopes.empty() && scopedRegions.empty(); }

  void collectDeclarations(mlir::Operation *root) {
    llvm::StringMap<llvm::SmallVector<mlir::Operation *>> byName;
    root->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      if (op != root && mlir::isa<mlir::omp::OutlineableOpenMPOpInterface>(op))
        return mlir::WalkResult::skip();
      llvm::StringRef name;
      if (auto decl = mlir::dyn_cast<fir::cg::XDeclareOp>(op))
        name = decl.getUniqName();
      else if (auto decl = mlir::dyn_cast<fir::DeclareValueOp>(op))
        name = decl.getUniqName();
      else
        return mlir::WalkResult::advance();
      byName[getNameInProcedure(name)].push_back(op);
      return mlir::WalkResult::advance();
    });
    // A region that redeclares a name in the same Fortran scope (e.g. a
    // private SIMD induction variable) needs its own lexical block.
    for (auto &[_, decls] : byName)
      for (mlir::Operation *decl : decls) {
        if (isTargetEntryDeclaration(*decl))
          continue;
        auto scope = getLexicalScope(decl->getLoc());
        if (decls.size() > 1 && decl->getParentOp() != root &&
            getLexicalScope(decl->getParentOp()->getLoc()) == scope)
          scopedRegions.insert(decl->getParentRegion());
        else if (scope)
          lexicalScopes.insert(scope);
      }
  }

  void run(mlir::Region &region, mlir::LLVM::DISubprogramAttr spAttr,
           fir::ScopeAttr enclosingScope = {}) {
    if (!prepared)
      visitRegion(region, getLexicalBlock(enclosingScope, {}, spAttr),
                  enclosingScope);
    for (auto [op, block] : operationBlocks) {
      if (hasDebugScope(op->getLoc()))
        continue;
      auto scope = prepared ? completeBlock(block, spAttr) : block;
      op->setLoc(builder.getFusedLoc({op->getLoc()}, scope));
    }
  }

  /// A target region has its own subprogram. Its position is visible in its
  /// parent, but scopes inside the region belong to the outlined function.
  llvm::SetVector<fir::ScopeAttr> collectImportScopes(mlir::Operation *root) {
    llvm::SetVector<fir::ScopeAttr> scopes;
    llvm::DenseSet<fir::ScopeAttr> seen;
    auto collect = [&](auto &self, fir::ScopeAttr scope) -> void {
      if (!scope || !scope.isConstruct() || !seen.insert(scope).second)
        return;
      self(self, scope.getParent());
      if (!scope.getUses().empty())
        scopes.insert(scope);
    };
    root->walk<mlir::WalkOrder::PreOrder>([&](mlir::Operation *op) {
      collect(collect, getLexicalScope(op->getLoc()));
      if (op != root && llvm::isa<mlir::omp::TargetOp>(op))
        return mlir::WalkResult::skip();
      return mlir::WalkResult::advance();
    });
    return scopes;
  }

  // Lay out import blocks and instruction scopes in the same traversal. A
  // BLOCK can nest inside a synthetic scope for an OpenMP private variable.
  auto prepareImports(mlir::Region &region,
                      llvm::ArrayRef<fir::ScopeAttr> importScopes,
                      mlir::LLVM::DISubprogramAttr self,
                      fir::ScopeAttr enclosingScope) {
    if (importScopes.empty())
      return importBlocks.getArrayRef();
    prepared = true;
    lexicalScopes.insert(importScopes.begin(), importScopes.end());
    visitRegion(region, getLexicalBlock(enclosingScope, {}, self),
                enclosingScope);
    return importBlocks.getArrayRef();
  }

  /// Return the scope of the operations in \p lexicalScope, given that those
  /// in \p outer, an enclosing lexical scope, are in \p scope.
  mlir::LLVM::DIScopeAttr getLexicalBlock(fir::ScopeAttr lexicalScope,
                                          fir::ScopeAttr outer,
                                          mlir::LLVM::DIScopeAttr scope) {
    if (!lexicalScope || !lexicalScope.isConstruct() || lexicalScope == outer)
      return scope;
    mlir::LLVM::DIScopeAttr parent =
        getLexicalBlock(lexicalScope.getParent(), outer, scope);
    if (!lexicalScopes.contains(lexicalScope))
      return parent;
    mlir::Location loc = lexicalScope.getLoc();
    // Repeated inclusions of a BLOCK have the same base position. Keep its
    // enclosing inclusion sites so the two blocks remain distinguishable.
    if (auto included =
            mlir::dyn_cast<mlir::FusedLocWith<fir::LocationKindArrayAttr>>(
                loc)) {
      auto kinds = included.getMetadata().getValue();
      auto locations = included.getLocations();
      if (kinds.size() == locations.size())
        for (size_t i = kinds.size(); i > 0; --i)
          if (kinds[i - 1].getValue() == fir::LocationKind::Inclusion)
            if (auto site =
                    mlir::dyn_cast<mlir::FileLineColLoc>(locations[i - 1]))
              parent = getBlock(parent, fir::getFileAttrFromLoc(site, fileAttr),
                                site.getLine(), site.getColumn());
    }
    auto fileLoc = loc->findInstanceOf<mlir::FileLineColLoc>();
    auto block =
        getBlock(parent, fir::getFileAttrFromLoc(loc, fileAttr),
                 fileLoc ? fileLoc.getLine() : 0,
                 fileLoc ? fileLoc.getColumn() : 0, lexicalScope.getId());
    if (prepared && !lexicalScope.getUses().empty())
      importBlocks.insert({lexicalScope, block});
    return block;
  }

  llvm::DenseSet<fir::ScopeAttr> lexicalScopes;
  llvm::SmallPtrSet<mlir::Region *, 4> scopedRegions;
private:
  mlir::LLVM::DILexicalBlockAttr getBlock(mlir::LLVM::DIScopeAttr parent,
                                          mlir::LLVM::DIFileAttr file,
                                          unsigned line, unsigned column,
                                          mlir::DistinctAttr sourceId = {}) {
    auto block = mlir::LLVM::DILexicalBlockAttr::get(
        builder.getContext(), parent, file, line, column, sourceId);
    if (!prepared && !sourceId)
      return block;
    auto &identified = identifiedBlocks[block];
    if (!identified)
      identified = mlir::LLVM::DILexicalBlockAttr::get(
          builder.getContext(), parent, file, line, column,
          mlir::DistinctAttr::create(builder.getUnitAttr()));
    return identified;
  }

  // Only retained nodes can refer to the subprogram's recursive self. Use
  // its completed definition in the copy attached to code or static storage,
  // which can survive filtering of the function or be translated before it.
  mlir::LLVM::DILexicalBlockAttr
  completeBlock(mlir::LLVM::DILexicalBlockAttr block,
                mlir::LLVM::DISubprogramAttr subprogram) {
    if (auto complete = completeBlocks.lookup(block))
      return complete;
    mlir::LLVM::DIScopeAttr parent = subprogram;
    if (auto outer =
            mlir::dyn_cast<mlir::LLVM::DILexicalBlockAttr>(block.getScope()))
      parent = completeBlock(outer, subprogram);
    auto complete = mlir::LLVM::DILexicalBlockAttr::get(
        builder.getContext(), parent, block.getFile(), block.getLine(),
        block.getColumn(), block.getId());
    completeBlocks.insert({block, complete});
    return complete;
  }

  // Keep the declarations of target entry arguments at subprogram scope.
  // Their prologue precedes the instructions in the source BLOCK, so LLVM
  // at -O0 would lose their locations in the BLOCK.
  static bool isTargetEntryDeclaration(mlir::Operation &op) {
    if (auto decl = llvm::dyn_cast<fir::cg::XDeclareOp>(op))
      if (auto arg = llvm::dyn_cast<mlir::BlockArgument>(decl.getMemref()))
        return arg.getOwner() == op.getBlock() &&
               arg.getOwner()->isEntryBlock() &&
               llvm::isa<mlir::omp::TargetOp>(op.getParentOp());
    return false;
  }

  /// The operations of \p region in \p lexicalScope, that of the operation that
  /// holds the region, are in \p scope.
  void visitRegion(mlir::Region &region, mlir::LLVM::DIScopeAttr scope,
                   fir::ScopeAttr lexicalScope) {
    if (region.empty())
      return;
    if (scopedRegions.contains(&region)) {
      auto [line, column] = getPosition(region.front());
      scope = getBlock(scope, fileAttr, line, column);
    }
    for (mlir::Operation &op : region.getOps()) {
      fir::ScopeAttr opLexicalScope = getLexicalScope(op.getLoc());
      if (!opLexicalScope)
        opLexicalScope = lexicalScope;
      mlir::LLVM::DIScopeAttr opScope =
          getLexicalBlock(opLexicalScope, lexicalScope, scope);
      // A target region carries the subprogram that describes it.
      if (auto block = mlir::dyn_cast<mlir::LLVM::DILexicalBlockAttr>(opScope))
        if (!isTargetEntryDeclaration(op))
          operationBlocks.emplace_back(&op, block);
      // The body of an outlined region becomes a separate function.
      if (llvm::isa<mlir::omp::OutlineableOpenMPOpInterface>(op))
        continue;
      for (mlir::Region &subRegion : op.getRegions())
        visitRegion(subRegion, opScope, opLexicalScope);
    }
  }

  /// Lexical blocks at the same position are the same attribute, and all the
  /// declarations of a name share a position, so skip the declarations.
  std::pair<unsigned, unsigned> getPosition(mlir::Block &block) {
    mlir::Operation *posOp = &block.front();
    for (mlir::Operation &op : block) {
      if (!llvm::isa<fir::cg::XDeclareOp, fir::DeclareValueOp>(op)) {
        posOp = &op;
        break;
      }
    }
    if (auto fileLoc = posOp->getLoc()->findInstanceOf<mlir::FileLineColLoc>())
      return {fileLoc.getLine(), fileLoc.getColumn()};
    return {0, 0};
  }

  mlir::LLVM::DIFileAttr fileAttr;
  mlir::OpBuilder builder;
  bool prepared = false;
  using BlockAttr = mlir::LLVM::DILexicalBlockAttr;
  llvm::DenseMap<BlockAttr, BlockAttr> identifiedBlocks, completeBlocks;
  llvm::SetVector<std::pair<fir::ScopeAttr, BlockAttr>> importBlocks;
  llvm::SmallVector<std::pair<mlir::Operation *, BlockAttr>> operationBlocks;
};
} // namespace

void AddDebugInfoPass::handleFuncOp(mlir::func::FuncOp funcOp,
                                    mlir::LLVM::DIFileAttr fileAttr,
                                    mlir::LLVM::DICompileUnitAttr cuAttr,
                                    fir::DebugTypeGenerator &typeGen,
                                    mlir::SymbolTable *symbolTable) {
  mlir::Location l = funcOp->getLoc();
  // If fused location has already been created then nothing to do
  // Otherwise, create a fused location. A function is described by a
  // DISubprogramAttr.
  if (debugInfoIsAlreadySet<mlir::LLVM::DISubprogramAttr>(l))
    return;

  mlir::MLIRContext *context = &getContext();
  mlir::OpBuilder builder(context);
  mlir::StringAttr fullName = mlir::StringAttr::get(context, funcOp.getName());
  mlir::Attribute attr = funcOp->getAttr(fir::getInternalFuncNameAttrName());
  mlir::StringAttr funcName =
      (attr) ? mlir::cast<mlir::StringAttr>(attr)
             : mlir::StringAttr::get(context, funcOp.getName());

  auto result = fir::NameUniquer::deconstruct(funcName);
  funcName = mlir::StringAttr::get(context, result.second.name);

  // try to use a better function name than _QQmain for the program statement
  bool isMain = false;
  if (funcName == fir::NameUniquer::doProgramEntry()) {
    isMain = true;
    // The main program symbol name is uppercased in the cooked character stream
    // so that it cannot clash with any other symbol. Go through the presentable
    // name so that the PROGRAM name is spelled the same way here as every other
    // name in the debug information.
    funcName =
        mlir::StringAttr::get(context, fir::getPresentableFunctionName(funcOp));
  }

  bool lineTableOrDirectivesOnly =
      debugLevel == mlir::LLVM::DIEmissionKind::LineTablesOnly ||
      debugLevel == mlir::LLVM::DIEmissionKind::DebugDirectivesOnly;

  mlir::LLVM::DISubroutineTypeAttr subTypeAttr = getSubroutineType(
      funcOp, typeGen, fileAttr, cuAttr, !lineTableOrDirectivesOnly);
  mlir::LLVM::DIFileAttr funcFileAttr = fir::getFileAttrFromLoc(l, fileAttr);

  // Only definitions need a distinct identifier and a compilation unit.
  mlir::DistinctAttr id, id2;
  mlir::LLVM::DIScopeAttr Scope = fileAttr;
  mlir::LLVM::DICompileUnitAttr compilationUnit;
  mlir::LLVM::DISubprogramFlags subprogramFlags =
      mlir::LLVM::DISubprogramFlags{};
  if (isOptimized)
    subprogramFlags = mlir::LLVM::DISubprogramFlags::Optimized;
  if (isMain)
    subprogramFlags =
        subprogramFlags | mlir::LLVM::DISubprogramFlags::MainSubprogram;
  if (!funcOp.isExternal()) {
    // Place holder and final function have to have different IDs, otherwise
    // translation code will reject one of them.
    id = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    id2 = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    compilationUnit = cuAttr;
    subprogramFlags =
        subprogramFlags | mlir::LLVM::DISubprogramFlags::Definition;
  }

  // Check if the function has the pure, elemental, or recursive procedure
  // attribute
  if (fir::hasProcedureAttr<fir::FortranProcedureFlagsEnum::pure>(funcOp))
    subprogramFlags = subprogramFlags | mlir::LLVM::DISubprogramFlags::Pure;

  if (fir::hasProcedureAttr<fir::FortranProcedureFlagsEnum::elemental>(funcOp))
    subprogramFlags =
        subprogramFlags | mlir::LLVM::DISubprogramFlags::Elemental;

  if (fir::hasProcedureAttr<fir::FortranProcedureFlagsEnum::recursive>(funcOp))
    subprogramFlags =
        subprogramFlags | mlir::LLVM::DISubprogramFlags::Recursive;

  unsigned line = fir::getLineFromLoc(l);
  fir::ScopeAttr procedureScope = getProcedureScope(funcOp);
  // A target device module holds the internal procedures and the outlined
  // target regions, but not the host procedure they are contained in, which
  // only the host runs. Scoping them at it would leave a DW_TAG_subprogram
  // with no code as their parent, and a debugger does not look inside such a
  // subtree, so scope them at the file instead. Nothing on the device reads a
  // variable through that scope, so only the name qualification is lost.
  if (fir::isInternalProcedure(funcOp) && !isTargetDevice) {
    // For contained functions, the scope is the parent subroutine.
    mlir::SymbolRefAttr sym = mlir::cast<mlir::SymbolRefAttr>(
        funcOp->getAttr(fir::getHostSymbolAttrName()));
    if (sym) {
      if (auto func =
              symbolTable->lookup<mlir::func::FuncOp>(sym.getLeafReference())) {
        // Make sure that parent is processed.
        handleFuncOp(func, fileAttr, cuAttr, typeGen, symbolTable);
        if (auto fusedLoc =
                mlir::dyn_cast_if_present<mlir::FusedLoc>(func.getLoc())) {
          if (auto spAttr =
                  mlir::dyn_cast_if_present<mlir::LLVM::DISubprogramAttr>(
                      fusedLoc.getMetadata()))
            Scope = spAttr;
        }
      }
    }
  } else if (procedureScope && procedureScope.getParent() &&
             procedureScope.getParent().isModule()) {
    // A separate module procedure is mangled with the module that declares its
    // interface, so only its scope names the submodule that defines it.
    Scope = getOrCreateModuleAttr(
        procedureScope.getParent().getDebugModuleName(), fileAttr, cuAttr);
  } else if (!result.second.modules.empty()) {
    Scope = getOrCreateModuleAttr(getDebugModuleName(result.second.modules),
                                  fileAttr, cuAttr);
  }

  auto collectImports = [&](mlir::LLVM::DISubprogramAttr self,
                            LexicalBlockBuilder &blocks,
                            llvm::ArrayRef<fir::ScopeAttr> importScopes,
                            mlir::Region &region,
                            fir::ScopeAttr enclosingScope = {}) {
    ImportList imports;
    if (procedureScope)
      addUseImports(procedureScope, self, fir::isInternalProcedure(funcOp),
                    imports, fileAttr, cuAttr);
    for (auto [scope, block] :
         blocks.prepareImports(region, importScopes, self, enclosingScope)) {
      ImportList blockImports;
      addUseImports(scope, block, /*isNestedScope=*/true, blockImports,
                    fileAttr, cuAttr);
      imports.nodes.append(blockImports.nodes);
    }
    return std::move(imports.nodes);
  };

  auto addTargetOpDISP = [&]() {
    // When we process the DeclareOp inside the OpenMP target region, all the
    // variables get the DISubprogram of the parent function of the target op as
    // the scope. In the codegen (to llvm ir), OpenMP target op results in the
    // creation of a separate function. As the variables in the debug info have
    // the DISubprogram of the parent function as the scope, the variables
    // need to be updated at codegen time to avoid verification failures.

    // This updating after the fact becomes more and more difficult when types
    // are dependent on local variables like in the case of variable size arrays
    // or string. We not only have to generate new variables but also new types.
    // We can avoid this problem by generating a DISubprogramAttr here for the
    // target op and make sure that all the variables inside the target region
    // get the correct scope in the first place.
    funcOp.walk([&](mlir::omp::TargetOp targetOp) {
      unsigned line = fir::getLineFromLoc(targetOp.getLoc());
      mlir::StringAttr name =
          getTargetFunctionName(context, targetOp.getLoc(), funcOp.getName());
      mlir::LLVM::DISubprogramFlags flags =
          mlir::LLVM::DISubprogramFlags::Definition |
          mlir::LLVM::DISubprogramFlags::LocalToUnit;
      if (isOptimized)
        flags = flags | mlir::LLVM::DISubprogramFlags::Optimized;

      mlir::DistinctAttr id =
          mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
      llvm::SmallVector<mlir::LLVM::DITypeAttr> types;
      if (!lineTableOrDirectivesOnly) {
        types.push_back(mlir::LLVM::DINullTypeAttr::get(context));
        for (auto arg : targetOp.getRegion().getArguments()) {
          auto tyAttr =
              typeGen.convertType(fir::unwrapRefType(arg.getType()), fileAttr,
                                  cuAttr, /*declOp=*/nullptr);
          types.push_back(tyAttr);
        }
      }
      unsigned CC = llvm::dwarf::DW_CC_normal;
      mlir::LLVM::DISubroutineTypeAttr spTy =
          mlir::LLVM::DISubroutineTypeAttr::get(context, CC, types);
      LexicalBlockBuilder targetBlocks(context, funcFileAttr);
      if (!lineTableOrDirectivesOnly)
        targetBlocks.collectDeclarations(targetOp);
      auto enclosingScope = getLexicalScope(targetOp.getLoc());
      llvm::SetVector<fir::ScopeAttr> targetImportScopes;
      if (!lineTableOrDirectivesOnly && procedureScope)
        targetImportScopes = targetBlocks.collectImportScopes(targetOp);
      if (lineTableOrDirectivesOnly ||
          ((!procedureScope || procedureScope.getUses().empty()) &&
           targetImportScopes.empty())) {
        auto spAttr = mlir::LLVM::DISubprogramAttr::get(
            context, id, compilationUnit, Scope, name, name, funcFileAttr, line,
            line, flags, spTy, /*retainedNodes=*/{}, /*annotations=*/{});
        if (!targetBlocks.empty())
          targetBlocks.run(targetOp.getRegion(), spAttr, enclosingScope);
        targetOp->setLoc(builder.getFusedLoc({targetOp.getLoc()}, spAttr));
        return;
      }
      mlir::DistinctAttr recId =
          mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
      auto spAttr = mlir::LLVM::DISubprogramAttr::get(
          context, recId, /*isRecSelf=*/true, id, compilationUnit, Scope, name,
          name, funcFileAttr, line, line, flags, spTy, /*retainedNodes=*/{},
          /*annotations=*/{});

      // Build the visible scope chain anew under this outlined subprogram.
      // Imports in an inner BLOCK can shadow the procedure's imports.
      auto imports =
          collectImports(spAttr, targetBlocks, targetImportScopes.getArrayRef(),
                         targetOp.getRegion(), enclosingScope);
      if (imports.empty()) {
        spAttr = mlir::LLVM::DISubprogramAttr::get(
            context, id, compilationUnit, Scope, name, name, funcFileAttr, line,
            line, flags, spTy, /*retainedNodes=*/{}, /*annotations=*/{});
      } else {
        id = mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
        spAttr = mlir::LLVM::DISubprogramAttr::get(
            context, recId, /*isRecSelf=*/false, id, compilationUnit, Scope,
            name, name, funcFileAttr, line, line, flags, spTy, imports,
            /*annotations=*/{});
      }
      if (!targetBlocks.empty())
        targetBlocks.run(targetOp.getRegion(), spAttr, enclosingScope);
      attachScopedVariables(recId, spAttr);
      targetOp->setLoc(builder.getFusedLoc({targetOp.getLoc()}, spAttr));
    });
  };

  // Don't process variables if user asked for line tables or debug directives
  // only.
  if (lineTableOrDirectivesOnly) {
    auto spAttr = mlir::LLVM::DISubprogramAttr::get(
        context, id, compilationUnit, Scope, funcName, fullName, funcFileAttr,
        line, line, subprogramFlags, subTypeAttr, /*retainedNodes=*/{},
        /*annotations=*/{});
    funcOp->setLoc(builder.getFusedLoc({l}, spAttr));
    addTargetOpDISP();
    annotateInlineLocations(funcOp);
    return;
  }

  // Constructs such as SELECT TYPE declare a name once per branch, and lowering
  // tags the code of each branch with a lexical scope. Give each scope that
  // declares such a name a lexical block, so that only the declaration of the
  // current branch is visible. A BLOCK construct may also declare a name of its
  // host again.
  LexicalBlockBuilder lexicalBlocks(context, funcFileAttr);
  lexicalBlocks.collectDeclarations(funcOp);

  // The BLOCK constructs with USE statements import entities in their own
  // lexical block.
  llvm::SetVector<fir::ScopeAttr> blockScopesWithUses;
  if (procedureScope)
    blockScopesWithUses = lexicalBlocks.collectImportScopes(funcOp);

  mlir::LLVM::DISubprogramAttr spAttr;
  llvm::SmallVector<mlir::Attribute> retainedNodes;
  if ((procedureScope && !procedureScope.getUses().empty()) ||
      !blockScopesWithUses.empty()) {
    mlir::DistinctAttr recId =
        mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
    // The debug attribute in MLIR are readonly once created. But in case of
    // imported entities, we have a circular dependency. The
    // DIImportedEntityAttr requires scope information (DISubprogramAttr in this
    // case) and DISubprogramAttr requires the list of imported entities. The
    // MLIR provides a way where a DISubprogramAttr an be created with a certain
    // recID and be used in places like DIImportedEntityAttr. After that another
    // DISubprogramAttr can be created with same recID but with list of entities
    // now available. The MLIR translation code takes care of updating the
    // references. Note that references will be updated only in the things that
    // are part of DISubprogramAttr (like DIImportedEntityAttr) so we have to
    // create the final DISubprogramAttr before we process local variables.
    // Look at DIRecursiveTypeAttrInterface for more details.
    mlir::LLVM::DISubprogramAttr spSelf = mlir::LLVM::DISubprogramAttr::get(
        context, recId, /*isRecSelf=*/true, id, compilationUnit, Scope,
        funcName, fullName, funcFileAttr, line, line, subprogramFlags,
        subTypeAttr, /*retainedNodes=*/{}, /*annotations=*/{});

    retainedNodes =
        collectImports(spSelf, lexicalBlocks, blockScopesWithUses.getArrayRef(),
                       funcOp.getBody());
    if (retainedNodes.empty()) {
      spAttr = mlir::LLVM::DISubprogramAttr::get(
          context, id, compilationUnit, Scope, funcName, fullName, funcFileAttr,
          line, line, subprogramFlags, subTypeAttr, /*retainedNodes=*/{},
          /*annotations=*/{});
    } else {
      spAttr = mlir::LLVM::DISubprogramAttr::get(
          context, recId, /*isRecSelf=*/false, id2, compilationUnit, Scope,
          funcName, fullName, funcFileAttr, line, line, subprogramFlags,
          subTypeAttr, retainedNodes, /*annotations=*/{});
    }
    attachScopedVariables(recId, spAttr);
  } else {
    spAttr = mlir::LLVM::DISubprogramAttr::get(
        context, id, compilationUnit, Scope, funcName, fullName, funcFileAttr,
        line, line, subprogramFlags, subTypeAttr, /*retainedNodes=*/{},
        /*annotations=*/{});
  }

  funcOp->setLoc(builder.getFusedLoc({l}, spAttr));
  addTargetOpDISP();

  // Find the first dummy_scope definition. This is the one of the current
  // function. The other ones may come from inlined calls. The variables inside
  // those inlined calls should not be identified as arguments of the current
  // function.
  mlir::Value dummyScope;
  funcOp.walk([&](fir::UndefOp undef) -> mlir::WalkResult {
    // TODO: delay fir.dummy_scope translation to undefined until
    // codegeneration. This is nicer and safer to match.
    if (llvm::isa<fir::DummyScopeType>(undef.getType())) {
      dummyScope = undef;
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });

  if (!lexicalBlocks.empty())
    lexicalBlocks.run(funcOp.getBody(), spAttr);
  annotateInlineLocations(funcOp);

  auto getVariableScope =
      [&](mlir::Operation *op) -> mlir::LLVM::DILocalScopeAttr {
    if (auto inlined = getInlinedVariableScope(op->getLoc()))
      return inlined;
    if (auto fused = mlir::dyn_cast<mlir::FusedLoc>(op->getLoc()))
      if (auto block =
              mlir::dyn_cast_if_present<mlir::LLVM::DILexicalBlockAttr>(
                  fused.getMetadata()))
        return block;
    return getScope(op, spAttr);
  };
  funcOp.walk([&](fir::cg::XDeclareOp declOp) {
    auto scope = getVariableScope(declOp);
    mlir::LLVM::DIScopeAttr enclosing = scope;
    while (auto block =
               mlir::dyn_cast<mlir::LLVM::DILexicalBlockAttr>(enclosing))
      enclosing = block.getScope();
    handleDeclareOp(declOp, fileAttr, scope,
                    mlir::cast<mlir::LLVM::DISubprogramAttr>(enclosing),
                    typeGen, symbolTable, dummyScope);
  });
  funcOp.walk([&](fir::DeclareValueOp declOp) {
    handleDeclareValueOp(declOp, fileAttr, getVariableScope(declOp), typeGen,
                         symbolTable, dummyScope);
  });
  // commonBlockMap ensures that we don't create multiple DICommonBlockAttr of
  // the same name in one function. But it is ok (rather required) to create
  // them in different functions if common block of the same name has been used
  // there.
  commonBlockMap.clear();
}

// Describe the source entity using the type and symbol of its live storage.
void AddDebugInfoPass::describeModuleVariable(
    fir::GlobalOp storage, fir::ModuleVarAttr source,
    mlir::LLVM::DIFileAttr fileAttr, mlir::LLVM::DICompileUnitAttr cuAttr,
    fir::DebugTypeGenerator &typeGen, fir::cg::XDeclareOp declOp) {
  auto module =
      getOrCreateModuleAttr(source.getModule().str(), fileAttr, cuAttr);
  mlir::LLVM::DIScopeAttr scope = module;
  bool member = bool(source.getType());
  if (!member && storage.getConstant() && !storage.isInitialized())
    return;
  if (auto common = source.getCommon()) {
    if (common.getValue().empty())
      common = mlir::StringAttr::get(&getContext(),
                                     Fortran::common::blankCommonObjectName);
    scope = mlir::LLVM::DICommonBlockAttr::get(
        &getContext(), module, /*decl=*/nullptr, common,
        fir::getFileAttrFromLoc(storage.getLoc(), fileAttr),
        fir::getLineFromLoc(storage.getLoc()));
  }
  auto type = typeGen.convertModuleVariableType(storage.getType(), source,
                                                fileAttr, scope, declOp);
  mlir::Location loc = mlir::isa<mlir::UnknownLoc>(source.getLoc())
                           ? storage.getLoc()
                           : mlir::Location(source.getLoc());
  bool local = storage.getLinkage() == fir::LinkageEnum::Internal;
  auto gv = mlir::LLVM::DIGlobalVariableAttr::get(
      &getContext(), scope, source.getName(),
      member || local ? mlir::StringAttr{} : storage.getSymNameAttr(),
      fir::getFileAttrFromLoc(loc, fileAttr), fir::getLineFromLoc(loc), type,
      local, member ? !module.getIsDecl() : storage.isInitialized(),
      /*alignInBits=*/0);
  mlir::LLVM::DIExpressionAttr expr;
  if (source.getOffset())
    expr = mlir::LLVM::DIExpressionAttr::get(
        &getContext(), {mlir::LLVM::DIExpressionElemAttr::get(
                           &getContext(), llvm::dwarf::DW_OP_plus_uconst,
                           source.getOffset())});
  auto expression =
      mlir::LLVM::DIGlobalVariableExpressionAttr::get(&getContext(), gv, expr);
  recordModuleVariable(source.getModule(), source.getName(),
                       {expression, storage, source.getIsPrivate()});
  // Attach an external aggregate member only when this unit imports it.
  if (!member || !module.getIsDecl())
    globalToGlobalExprsMap[storage].insert(expression);
}

// Imports need their targets before any procedure is processed. A declaration
// of the variable can provide shape information absent from the storage type.
void AddDebugInfoPass::collectModuleVariables(
    mlir::LLVM::DIFileAttr fileAttr, mlir::LLVM::DICompileUnitAttr cuAttr,
    fir::DebugTypeGenerator &typeGen, mlir::SymbolTable &symbolTable) {
  llvm::DenseMap<fir::GlobalOp, llvm::SmallVector<fir::cg::XDeclareOp>>
      declarations;
  getOperation().walk([&](fir::cg::XDeclareOp decl) {
    if (auto storage = getAddressedGlobal(decl, symbolTable))
      declarations[storage].push_back(decl);
  });
  auto findDeclare =
      [&](fir::GlobalOp storage,
          fir::ModuleVarAttr source = {}) -> fir::cg::XDeclareOp {
    auto it = declarations.find(storage);
    if (it != declarations.end())
      for (fir::cg::XDeclareOp decl : it->second)
        if (decl.getUniqName() == storage.getSymName() ||
            (source && describesDeclaredVariable(source, decl)))
          return decl;
    return {};
  };
  for (fir::GlobalOp storage : getOperation().getOps<fir::GlobalOp>()) {
    if (auto exprs = getGlobalVariableExpressions(storage)) {
      for (auto expr :
           exprs.getAsRange<mlir::LLVM::DIGlobalVariableExpressionAttr>()) {
        auto gv = expr.getVar();
        auto scope = gv.getScope();
        if (auto common =
                mlir::dyn_cast_if_present<mlir::LLVM::DICommonBlockAttr>(scope))
          scope = common.getScope();
        if (auto mod =
                mlir::dyn_cast_if_present<mlir::LLVM::DIModuleAttr>(scope))
          recordModuleVariable(mod.getName(), gv.getName(), {expr, {}});
      }
    } else if (auto records = storage.getModuleVarsAttr()) {
      for (auto source : records.getAsRange<fir::ModuleVarAttr>())
        describeModuleVariable(storage, source, fileAttr, cuAttr, typeGen,
                               source.getType() ? fir::cg::XDeclareOp{}
                                                : findDeclare(storage, source));
    } else {
      // Older FIR describes ordinary module data through its uniqued name.
      auto [kind, name] = fir::NameUniquer::deconstruct(storage.getSymName());
      if (isDataObjectName(kind) && isModuleLevelName(name))
        handleGlobalOp(storage, fileAttr, cuAttr, typeGen,
                       findDeclare(storage));
    }
  }
  // A named import may outlive every executable use of its storage. Emit a
  // declaration reachable from the import, without an address expression on
  // an LLVM global or the compile unit.
  if (auto loc = getOperation()
                     .getLoc()
                     ->findInstanceOf<mlir::FusedLocWith<mlir::ArrayAttr>>())
    for (mlir::Attribute entry : loc.getMetadata()) {
      auto decl = mlir::dyn_cast<fir::ImportedVarAttr>(entry);
      if (!decl)
        continue;
      auto source = decl.getSource();
      if (moduleVariables.contains({source.getModule(), source.getName()}))
        continue;
      auto module =
          getOrCreateModuleAttr(source.getModule().str(), fileAttr, cuAttr);
      auto type = typeGen.convertModuleVariableType(decl.getType(), source,
                                                    fileAttr, module, {});
      auto gv = mlir::LLVM::DIGlobalVariableAttr::get(
          &getContext(), module, source.getName(), decl.getLinkageName(),
          fir::getFileAttrFromLoc(source.getLoc(), fileAttr),
          fir::getLineFromLoc(source.getLoc()), type, /*isLocalToUnit=*/false,
          /*isDefined=*/false, /*alignInBits=*/0);
      auto expr = mlir::LLVM::DIGlobalVariableExpressionAttr::get(
          &getContext(), gv, mlir::LLVM::DIExpressionAttr{});
      recordModuleVariable(source.getModule(), source.getName(),
                           {expr, {}, source.getIsPrivate()});
    }
}

// Collect the public data objects that a whole-module USE makes visible.
const AddDebugInfoPass::ModuleBindings &
AddDebugInfoPass::getModuleBindings(mlir::StringAttr module) {
  // Insert before following edges, including cycles in hand-written FIR.
  auto [iter, inserted] = moduleBindings.try_emplace(module);
  if (!inserted)
    return iter->second;
  ModuleBindings bindings;
  for (mlir::StringAttr name : moduleVariableNames.lookup(module))
    if (!moduleVariables.lookup({module, name}).isPrivate)
      bindings.objects.insert(fir::UseEntityAttr::get(
          &getContext(), name, /*name=*/{}, module, /*declaredName=*/{}));

  fir::ScopeAttr scope = moduleScopes.lookup(module.getValue());
  if (!scope || mlir::isa<mlir::UnknownLoc>(scope.getLoc()))
    bindings.externalModules[module];
  if (scope)
    collectUseBindings(scope.getUses(), bindings);
  auto &slot = moduleBindings[module];
  slot = std::move(bindings);
  return slot;
}

void AddDebugInfoPass::collectUseBindings(llvm::ArrayRef<fir::UseAttr> uses,
                                          ModuleBindings &bindings) {
  llvm::MapVector<mlir::StringAttr, llvm::SmallVector<fir::UseAttr>> byModule;
  for (fir::UseAttr use : uses)
    byModule[use.getModule()].push_back(use);
  for (auto &[usedModule, statements] : byModule) {
    ModuleBindings::Names renamed;
    fir::UseAttr whole;
    for (fir::UseAttr use : statements) {
      if (!use.getOnly() && !whole)
        whole = use;
      for (fir::UseEntityAttr entity : use.getEntities()) {
        mlir::StringAttr local = entity.getLocalName();
        mlir::StringAttr declared = use.getEntityName(entity);
        bindings.objects.insert(fir::UseEntityAttr::get(
            &getContext(), local, /*name=*/{}, use.getEntityModule(entity),
            declared == local ? mlir::StringAttr{} : declared));
        if (entity.getName())
          renamed.insert(entity.getUseName());
      }
    }
    if (!whole)
      continue;

    const ModuleBindings &child = getModuleBindings(usedModule);
    for (fir::UseEntityAttr object : child.objects)
      if (!renamed.contains(object.getLocalName()))
        bindings.objects.insert(object);
    for (const auto &[external, childImport] : child.externalModules) {
      ModuleBindings::Names path = childImport.excluded;
      for (fir::UseAttr use : statements)
        for (fir::UseEntityAttr entity : use.getEntities())
          if (entity.getName() &&
              (usedModule == external ||
               (use.getEntityModule(entity) == external &&
                entity.getUseName() == use.getEntityName(entity))))
            path.insert(entity.getUseName());
      auto [it, inserted] = bindings.externalModules.try_emplace(external);
      if (inserted)
        it->second = {std::move(path), whole.getLoc()};
      else
        it->second.excluded.remove_if(
            [&](mlir::StringAttr name) { return !path.contains(name); });
    }
  }
}

// A debugger can treat imported declarations in an abstract inline scope as
// global aliases. Describe unambiguous ONLY bindings to local definitions as
// scoped variables sharing the original storage. Apply the same description
// to an out-of-line copy of the source procedure. Whole modules, ambiguous
// names and external declarations retain their import semantics.
void AddDebugInfoPass::describeScopedOnlyBindings(fir::ScopeAttr source,
                                                  mlir::LLVM::DIScopeAttr scope,
                                                  ImportList &imports) {
  bool inlined = inlineScopes.contains(source);
  if ((!inlined && reusedRenames.empty()) || imports.nodes.empty() ||
      !llvm::all_of(source.getUses(),
                    [](fir::UseAttr use) { return use.getOnly(); }))
    return;
  auto owner = scope;
  while (auto block = mlir::dyn_cast<mlir::LLVM::DILexicalBlockAttr>(owner))
    owner = block.getScope();
  auto subprogram = mlir::cast<mlir::LLVM::DISubprogramAttr>(owner);
  llvm::DenseMap<mlir::StringAttr, const ModuleVariable *> bindings;
  for (fir::UseAttr use : source.getUses())
    for (fir::UseEntityAttr entity : use.getEntities()) {
      auto found = moduleVariables.find(
          {use.getEntityModule(entity), use.getEntityName(entity)});
      const auto *variable =
          found == moduleVariables.end() ? nullptr : &found->second;
      auto [it, inserted] =
          bindings.try_emplace(entity.getLocalName(), variable);
      if (!inserted && it->second != variable)
        it->second = nullptr;
    }
  llvm::erase_if(imports.nodes, [&](mlir::Attribute node) {
    auto import = mlir::cast<mlir::LLVM::DIImportedEntityAttr>(node);
    auto gv = mlir::cast<mlir::LLVM::DIGlobalVariableAttr>(import.getEntity());
    auto name = import.getName() ? import.getName() : gv.getName();
    if (!inlined && !reusedRenames.contains(name))
      return false;
    const ModuleVariable *variable = bindings.lookup(name);
    auto storage = variable ? variable->storage : fir::GlobalOp{};
    if (!storage || !storage.isInitialized())
      return false;
    auto *context = &getContext();
    auto view = mlir::LLVM::DIGlobalVariableAttr::get(
        context, scope, name, /*linkageName=*/{}, import.getFile(),
        import.getLine(), gv.getType(), /*isLocalToUnit=*/true,
        /*isDefined=*/true, gv.getAlignInBits());
    auto expression = mlir::LLVM::DIGlobalVariableExpressionAttr::get(
        context, view, variable->expression.getExpr());
    pendingScopedVariables[subprogram.getRecId()].emplace_back(
        variable->storage, expression);
    // LLVM translation retains a scoped global expression on its subprogram.
    return true;
  });
}

// A debugger looking up an imported declaration without an address may use
// the local Fortran name as an ELF symbol. A scoped declaration of the alias
// gives its linkage name without an address or a relocation.
void AddDebugInfoPass::describeRenamedBindings(fir::ScopeAttr source,
                                               mlir::LLVM::DIScopeAttr scope,
                                               ImportList &imports,
                                               const ModuleBindings *visible) {
  using Import = mlir::LLVM::DIImportedEntityAttr;
  llvm::MapVector<mlir::StringAttr, Import> aliases;
  auto collect = [&](mlir::Attribute node) {
    auto import = mlir::dyn_cast<Import>(node);
    if (!import || !import.getName())
      return;
    auto gv =
        mlir::dyn_cast<mlir::LLVM::DIGlobalVariableAttr>(import.getEntity());
    if (!gv)
      return;
    aliases.try_emplace(import.getName(), import);
  };
  for (mlir::Attribute node : imports.nodes)
    if (auto import = mlir::dyn_cast<Import>(node)) {
      collect(import);
      for (auto element : import.getElements())
        collect(element);
    }
  if (aliases.empty())
    return;

  // Resolve the spelling across every USE path before giving it an address.
  ModuleBindings all;
  if (!visible) {
    collectUseBindings(source.getUses(), all);
    visible = &all;
  }
  llvm::DenseSet<mlir::StringAttr> seen, ambiguous;
  for (fir::UseEntityAttr object : visible->objects)
    if (!seen.insert(object.getLocalName()).second)
      ambiguous.insert(object.getLocalName());

  llvm::MapVector<mlir::StringAttr, mlir::Attribute> views;
  for (const auto &[name, import] : aliases) {
    if (ambiguous.contains(name)) {
      // Named imported declarations can make a debugger choose one of the
      // candidates, or an enclosing variable of the same name. Preserve the
      // candidates and mark their local spelling as having no unique value.
      auto type = mlir::LLVM::DIBasicTypeAttr::get(
          &getContext(), llvm::dwarf::DW_TAG_unspecified_type,
          "ambiguous USE association", /*sizeInBits=*/0, /*encoding=*/0);
      imports.nodes.push_back(mlir::LLVM::DILocalVariableAttr::get(
          &getContext(), scope, name, import.getFile(), import.getLine(),
          /*arg=*/0, /*alignInBits=*/0, type, mlir::LLVM::DIFlags::Artificial));
      continue;
    }
    auto gv = mlir::cast<mlir::LLVM::DIGlobalVariableAttr>(import.getEntity());
    if (gv.getIsDefined() || !gv.getLinkageName())
      continue;
    auto module = mlir::dyn_cast<mlir::LLVM::DIModuleAttr>(gv.getScope());
    if (!module)
      continue;
    auto it = moduleVariables.find({module.getName(), gv.getName()});
    if (it == moduleVariables.end())
      continue;
    auto storage = it->second.storage;
    if (storage &&
        (storage.getDataAttr() ||
         !fir::isa_trivial(fir::unwrapSequenceType(storage.getType()))))
      continue;
    auto view = mlir::LLVM::DIGlobalVariableAttr::get(
        &getContext(), scope, name, gv.getLinkageName(), import.getFile(),
        import.getLine(), gv.getType(), /*isLocalToUnit=*/false,
        /*isDefined=*/false, gv.getAlignInBits());
    views[name] = mlir::LLVM::DIGlobalVariableExpressionAttr::get(
        &getContext(), view, mlir::LLVM::DIExpressionAttr{});
  }
  // Standalone renames need only the declaration. Keep the rename children
  // of imported modules: they exclude the original spelling from that path.
  for (mlir::Attribute &node : imports.nodes)
    if (auto import = mlir::dyn_cast<Import>(node))
      if (auto it = views.find(import.getName()); it != views.end()) {
        node = it->second;
        it->second = {};
      }
  for (const auto &entry : views)
    if (entry.second)
      imports.nodes.push_back(entry.second);
}

// The global is an independent entry point into the scope graph. Its view
// must reach the complete subprogram even when translated before the code.
void AddDebugInfoPass::attachScopedVariables(
    mlir::DistinctAttr recId, mlir::LLVM::DISubprogramAttr subprogram) {
  auto it = pendingScopedVariables.find(recId);
  if (it == pendingScopedVariables.end())
    return;
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement([&](mlir::LLVM::DISubprogramAttr owner) {
    return std::make_pair(owner.getRecId() == recId ? subprogram : owner,
                          mlir::WalkResult::skip());
  });
  for (auto [storage, expression] : it->second)
    globalToGlobalExprsMap[storage].insert(replacer.replace(expression));
  pendingScopedVariables.erase(it);
}

// Interpret all USE statements in one scoping unit together (F2023
// 14.2.2p6-7). A rename in any statement suppresses the original use-name
// in every unrestricted USE of that module. An explicit ONLY can restore it.
void AddDebugInfoPass::addUseImports(fir::ScopeAttr sourceScope,
                                     mlir::LLVM::DIScopeAttr diScope,
                                     bool isNestedScope, ImportList &imports,
                                     mlir::LLVM::DIFileAttr fileAttr,
                                     mlir::LLVM::DICompileUnitAttr cuAttr) {
  mlir::MLIRContext *context = &getContext();
  llvm::MapVector<mlir::StringAttr, llvm::SmallVector<fir::UseAttr>>
      usesByModule;
  llvm::DenseSet<mlir::StringAttr> importedWholeModules;
  bool hasExternalReexports = false;
  for (fir::UseAttr use : sourceScope.getUses()) {
    usesByModule[use.getModule()].push_back(use);
    if (!use.getOnly())
      importedWholeModules.insert(use.getModule());
  }

  for (auto &[module, uses] : usesByModule) {
    auto whole =
        llvm::find_if(uses, [](fir::UseAttr use) { return !use.getOnly(); });
    const bool importsWholeModule = whole != uses.end();
    llvm::DenseSet<mlir::StringAttr> renamedUseNames;
    llvm::DenseSet<std::pair<mlir::Attribute, mlir::Attribute>> renameLabels;
    llvm::SmallVector<mlir::LLVM::DINodeAttr> renames, declarations;
    auto addDeclaration = [&](fir::UseAttr use, fir::UseEntityAttr entity,
                              mlir::StringAttr local, bool isRename) {
      auto iter = moduleVariables.find(
          {use.getEntityModule(entity), use.getEntityName(entity)});
      if (iter == moduleVariables.end())
        return;
      const auto &variable = iter->second;
      if (variable.storage)
        globalToGlobalExprsMap[variable.storage].insert(variable.expression);
      auto gv = variable.expression.getVar();
      // A debugger uses the children of the whole-module import to hide its
      // renamed members. Each imported module needs its own rename list.
      bool scopedRename = isRename && importsWholeModule;
      auto &seen = scopedRename ? renameLabels : imports.declarations;
      if (!seen.insert({gv, local}).second)
        return;
      if (local == gv.getName())
        local = {};
      (scopedRename ? renames : declarations)
          .push_back(mlir::LLVM::DIImportedEntityAttr::get(
              context, llvm::dwarf::DW_TAG_imported_declaration, diScope, gv,
              fir::getFileAttrFromLoc(use.getLoc(), fileAttr),
              fir::getLineFromLoc(use.getLoc()), local, /*elements=*/{}));
    };

    for (fir::UseAttr use : uses)
      for (fir::UseEntityAttr entity : use.getEntities()) {
        if (entity.getName())
          renamedUseNames.insert(entity.getUseName());
        addDeclaration(use, entity, entity.getLocalName(),
                       /*isRename=*/bool(entity.getName()));
      }

    if (importsWholeModule) {
      auto loc = whole->getLoc();
      auto importFile = fir::getFileAttrFromLoc(loc, fileAttr);
      unsigned importLine = fir::getLineFromLoc(loc);
      imports.nodes.push_back(mlir::LLVM::DIImportedEntityAttr::get(
          context, llvm::dwarf::DW_TAG_imported_module, diScope,
          getOrCreateModuleAttr(module.str(), fileAttr, cuAttr), importFile,
          importLine, /*name=*/nullptr, renames));
      // GDB searches enclosing declarations before an imported module. Emit
      // individual bindings in nested scopes and for re-exported names.
      const ModuleBindings &bindings = getModuleBindings(module);
      hasExternalReexports |=
          llvm::any_of(bindings.externalModules, [&](const auto &item) {
            return !importedWholeModules.contains(item.first);
          });
      for (fir::UseEntityAttr entity : bindings.objects)
        if ((isNestedScope || entity.getModule() != module) &&
            !renamedUseNames.contains(entity.getLocalName()))
          addDeclaration(*whole, entity, entity.getLocalName(),
                         /*isRename=*/false);
    }
    imports.nodes.append(declarations.begin(), declarations.end());
  }

  // An external module can supply variables with no storage in this unit.
  // A transitive imported_module must carry the renames still in effect in
  // this scope, just as a direct imported_module does.
  if (!hasExternalReexports) {
    describeScopedOnlyBindings(sourceScope, diScope, imports);
    describeRenamedBindings(sourceScope, diScope, imports);
    return;
  }
  ModuleBindings visible;
  collectUseBindings(sourceScope.getUses(), visible);
  for (const auto &[external, import] : visible.externalModules) {
    if (importedWholeModules.contains(external))
      continue;
    llvm::SmallVector<mlir::LLVM::DINodeAttr> renames;
    ModuleBindings::Names covered;
    const auto &excluded = import.excluded;
    auto loc = import.useLoc;
    if (!excluded.empty()) {
      for (fir::UseEntityAttr entity : visible.objects) {
        mlir::StringAttr name = entity.getDeclaredName()
                                    ? entity.getDeclaredName()
                                    : entity.getLocalName();
        if (entity.getModule() != external || !excluded.contains(name))
          continue;
        // An explicit ONLY item can restore the original name.
        if (name == entity.getLocalName()) {
          covered.insert(name);
          continue;
        }
        auto it = moduleVariables.find({external, name});
        if (it == moduleVariables.end())
          continue;
        auto gv = it->second.expression.getVar();
        renames.push_back(mlir::LLVM::DIImportedEntityAttr::get(
            context, llvm::dwarf::DW_TAG_imported_declaration, diScope, gv,
            fir::getFileAttrFromLoc(loc, fileAttr), fir::getLineFromLoc(loc),
            entity.getLocalName(),
            /*elements=*/{}));
        covered.insert(name);
      }
      // Without a declaration for a renamed object we cannot describe its
      // exclusion in DWARF. Keep the individual visible bindings above.
      if (covered.size() != excluded.size())
        continue;
    }
    imports.nodes.push_back(mlir::LLVM::DIImportedEntityAttr::get(
        context, llvm::dwarf::DW_TAG_imported_module, diScope,
        getOrCreateModuleAttr(external.str(), fileAttr, cuAttr),
        fir::getFileAttrFromLoc(loc, fileAttr), fir::getLineFromLoc(loc),
        /*name=*/{}, renames));
  }
  describeRenamedBindings(sourceScope, diScope, imports, &visible);
}

// A submodule has access to everything in the submodule directly above it, and
// through that one to the whole of its ancestry, but the name of its
// DW_TAG_module says nothing about it. Import the parent into each submodule,
// as gfortran does, so that a debugger stopped in a procedure of a submodule
// can still find the entities declared above it. The imports of a nested
// submodule form a chain that it walks up to the module at the root.
//
// These belong to the compile unit rather than to any one procedure, so that a
// submodule needs a single one however many procedures it holds. That makes the
// compile unit refer to a module that refers back to it, which is what the
// recursive attribute the caller builds is for.
//
// The modules named here are built directly rather than taken from the cache,
// because they name the placeholder unit while every other use of them names
// the real one, and only the latter should be handed out. Everything else about
// them is settled before either is built, so the two describe the same module
// and become one once the unit they name is resolved.
llvm::SmallVector<mlir::LLVM::DINodeAttr>
AddDebugInfoPass::buildSubmoduleImports(
    llvm::ArrayRef<fir::ScopeAttr> moduleScopes,
    mlir::LLVM::DIFileAttr fileAttr, mlir::LLVM::DIScopeAttr cuAttr) {
  mlir::MLIRContext *context = &getContext();
  llvm::SmallVector<mlir::LLVM::DINodeAttr> imports;
  for (fir::ScopeAttr moduleScope : moduleScopes) {
    if (!moduleScope.getParent() ||
        mlir::isa<mlir::UnknownLoc>(moduleScope.getLoc()))
      continue;
    mlir::Location loc = moduleScope.getLoc();
    imports.push_back(mlir::LLVM::DIImportedEntityAttr::get(
        context, llvm::dwarf::DW_TAG_imported_module,
        createModuleAttr(moduleScope.getDebugModuleName(), fileAttr, cuAttr),
        createModuleAttr(moduleScope.getParent().getDebugModuleName(), fileAttr,
                         cuAttr),
        fir::getFileAttrFromLoc(loc, fileAttr), fir::getLineFromLoc(loc),
        /*name=*/mlir::StringAttr(), /*elements=*/{}));
  }
  return imports;
}

void AddDebugInfoPass::runOnOperation() {
  mlir::ModuleOp module = getOperation();
  mlir::MLIRContext *context = &getContext();
  mlir::SymbolTable symbolTable(module);
  if (auto offloadMod =
          mlir::dyn_cast<mlir::omp::OffloadModuleInterface>(*module))
    isTargetDevice = offloadMod.getIsTargetDevice();
  // Work out which modules this compilation unit defines. It has to be settled
  // before any DIModuleAttr is built, because the attribute is immutable and
  // the first member to mention a module fixes it for all the others. Lowering
  // lists them in the location of the module: no individual member can say it.
  // An array named constant from an intrinsic module, for one, is materialized
  // locally in every unit that uses it, although the module is defined in no
  // object file at all.
  llvm::SmallVector<fir::ScopeAttr> listedModuleScopes;
  moduleMap.clear();
  inlineScopes.clear();
  reusedRenames.clear();
  pendingScopedVariables.clear();
  moduleScopes.clear();
  definedModuleLocs.clear();
  moduleVariables.clear();
  moduleVariableNames.clear();
  moduleBindings.clear();
  globalToGlobalExprsMap.clear();
  if (auto fusedLoc =
          module.getLoc()
              ->findInstanceOf<mlir::FusedLocWith<mlir::ArrayAttr>>())
    for (mlir::Attribute attr : fusedLoc.getMetadata())
      if (auto moduleScope = mlir::dyn_cast<fir::ScopeAttr>(attr);
          moduleScope && moduleScope.isModule()) {
        listedModuleScopes.push_back(moduleScope);
        moduleScopes[moduleScope.getDebugModuleName()] = moduleScope;
      }
  for (fir::GlobalOp storage : module.getOps<fir::GlobalOp>())
    if (auto records = storage.getModuleVarsAttr())
      for (auto source : records.getAsRange<fir::ModuleVarAttr>())
        if (!mlir::isa<mlir::UnknownLoc>(source.getLoc()))
          definedModuleLocs.try_emplace(source.getModule().getValue(),
                                        source.getLoc());
  llvm::StringRef fileName;
  std::string filePath;
  std::optional<mlir::DataLayout> dl =
      fir::support::getOrSetMLIRDataLayout(module, /*allowDefaultLayout=*/true);
  if (!dl) {
    mlir::emitError(module.getLoc(), "Missing data layout attribute in module");
    signalPassFailure();
    return;
  }
  mlir::OpBuilder builder(context);
  if (dwarfVersion > 0) {
    mlir::OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPointToEnd(module.getBody());
    llvm::SmallVector<mlir::Attribute> moduleFlags;
    mlir::IntegerType int32Ty = mlir::IntegerType::get(context, 32);
    moduleFlags.push_back(builder.getAttr<mlir::LLVM::ModuleFlagAttr>(
        mlir::LLVM::ModFlagBehavior::Max,
        mlir::StringAttr::get(context, "Dwarf Version"),
        mlir::IntegerAttr::get(int32Ty, dwarfVersion)));
    mlir::LLVM::ModuleFlagsOp::create(builder, module.getLoc(),
                                      builder.getArrayAttr(moduleFlags));
  }
  // We need 2 type of file paths here.
  // 1. Name of the file as was presented to compiler. This can be absolute
  // or relative to 2.
  // 2. Current working directory
  //
  // We are also dealing with 2 different situations below. One is normal
  // compilation where we will have a value in 'inputFilename' and we can
  // obtain the current directory using 'current_path'.
  // The 2nd case is when this pass is invoked directly from 'fir-opt' tool.
  // In that case, 'inputFilename' may be empty. Location embedded in the
  // module will be used to get file name and its directory.
  if (inputFilename.empty()) {
    if (auto fileLoc =
            module.getLoc()->findInstanceOf<mlir::FileLineColLoc>()) {
      fileName = llvm::sys::path::filename(fileLoc.getFilename().getValue());
      filePath = llvm::sys::path::parent_path(fileLoc.getFilename().getValue());
    } else
      fileName = "-";
  } else {
    fileName = inputFilename;
    llvm::SmallString<256> cwd;
    if (!llvm::sys::fs::current_path(cwd))
      filePath = cwd.str();
  }

  mlir::LLVM::DIFileAttr fileAttr =
      mlir::LLVM::DIFileAttr::get(context, fileName, filePath);
  // Match Clang style by starting with the full compiler version and
  // appending -dwarf-debug-flags content when provided.
  std::string producerString = Fortran::common::getFlangFullVersion();
  if (!dwarfDebugFlags.empty())
    producerString += " " + dwarfDebugFlags;
  mlir::StringAttr producer = mlir::StringAttr::get(context, producerString);
  // A unit that only emits line directives has no .debug_info, so the header
  // of its compile unit, and with it the label the DWARF 5 accelerator table
  // points at, is never written. Asking for a name table would have that table
  // reference a label that does not exist. Clang leaves the name table off for
  // the same reason.
  mlir::LLVM::DINameTableKind cuNameTableKind =
      debugLevel == mlir::LLVM::DIEmissionKind::DebugDirectivesOnly
          ? mlir::LLVM::DINameTableKind::None
          : nameTableKind;
  // Each submodule compiled here imports the one above it, and those entries
  // hang off the compile unit. They are scoped at modules that name the unit
  // they are part of, so build them against a placeholder of it first, and give
  // the unit the matching recursive id once it holds them.
  mlir::DistinctAttr cuRecId =
      mlir::DistinctAttr::create(mlir::UnitAttr::get(context));
  llvm::SmallVector<mlir::LLVM::DINodeAttr> cuImports = buildSubmoduleImports(
      listedModuleScopes, fileAttr,
      mlir::cast<mlir::LLVM::DICompileUnitAttr>(
          mlir::LLVM::DICompileUnitAttr::getRecSelf(cuRecId)));

  mlir::LLVM::DICompileUnitAttr cuAttr = mlir::LLVM::DICompileUnitAttr::get(
      mlir::DistinctAttr::create(mlir::UnitAttr::get(context)),
      llvm::dwarf::getLanguage("DW_LANG_Fortran95"), fileAttr, producer,
      isOptimized, debugLevel, debugInfoForProfiling, cuNameTableKind,
      splitDwarfFile.empty() ? mlir::StringAttr()
                             : mlir::StringAttr::get(context, splitDwarfFile),
      cuImports);
  // A unit that compiles no submodule holds no import, and stays as it was.
  if (!cuImports.empty())
    cuAttr =
        mlir::cast<mlir::LLVM::DICompileUnitAttr>(cuAttr.withRecId(cuRecId));

  fir::DebugTypeGenerator typeGen(
      module, &symbolTable, *dl, boundsInStackSlots,
      [&](llvm::ArrayRef<std::string> modules) -> mlir::LLVM::DIScopeAttr {
        return getOrCreateModuleAttr(getDebugModuleName(modules), fileAttr,
                                     cuAttr);
      });

  if (debugLevel == mlir::LLVM::DIEmissionKind::Full)
    collectModuleVariables(fileAttr, cuAttr, typeGen, symbolTable);

  prepareInlineScopes(module, fileAttr, cuAttr, typeGen);
  module.walk([&](mlir::func::FuncOp funcOp) {
    handleFuncOp(funcOp, fileAttr, cuAttr, typeGen, &symbolTable);
  });
  // Attach all module and procedure views of each global together.
  for (auto &[global, exprs] : globalToGlobalExprsMap) {
    auto arrayAttr = mlir::ArrayAttr::get(context, exprs.getArrayRef());
    global->setLoc(builder.getFusedLoc({global.getLoc()}, arrayAttr));
  }
  // Process any global which was not processed through DeclareOp.
  if (debugLevel == mlir::LLVM::DIEmissionKind::Full) {
    // Process 'GlobalOp' only if full debug info is requested.
    for (auto globalOp : module.getOps<fir::GlobalOp>())
      handleGlobalOp(globalOp, fileAttr, cuAttr, typeGen,
                     /*declOp=*/nullptr);
  }
  for (auto globalOp : module.getOps<fir::GlobalOp>())
    globalOp.removeModuleVarsAttr();
}

std::unique_ptr<mlir::Pass>
fir::createAddDebugInfoPass(fir::AddDebugInfoOptions options) {
  return std::make_unique<AddDebugInfoPass>(options);
}

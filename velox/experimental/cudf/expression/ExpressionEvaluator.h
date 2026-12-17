/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "velox/experimental/cudf/expression/ExpressionEvaluatorRegistry.h"

#include "velox/core/Expressions.h"
#include "velox/expression/FunctionSignature.h"
#include "velox/type/Type.h"

#include <cudf/column/column.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/buffer>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

namespace facebook::velox::core {
class QueryCtx;
} // namespace facebook::velox::core

namespace facebook::velox::cudf_velox {

// Holds either a non-owning cudf::column_view (zero-copy) or an owning
// cudf::column (materialised result).
using ColumnOrView =
    std::variant<cudf::column_view, std::unique_ptr<cudf::column>>;

// Helper to always obtain a column_view.
inline cudf::column_view asView(ColumnOrView& holder) {
  return std::visit(
      [](auto& h) -> cudf::column_view {
        using T = std::decay_t<decltype(h)>;
        if constexpr (std::is_same_v<T, cudf::column_view>) {
          return h;
        } else {
          return h->view();
        }
      },
      holder);
}

// Helper to convert a table_view to a vector of column_views.
inline std::vector<cudf::column_view> tableViewToColumnViews(
    cudf::table_view tableView) {
  std::vector<cudf::column_view> result;
  result.reserve(tableView.num_columns());
  for (cudf::size_type i = 0; i < tableView.num_columns(); ++i) {
    result.push_back(tableView.column(i));
  }
  return result;
}

// Throws a VeloxUserError with userMessage if any non-null entry of cond is
// false. cond must be a BOOL8 column. Does nothing for empty or all-null
// columns.
void checkAllTrue(
    cudf::column_view cond,
    std::string_view userMessage,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

class CudfFunction {
 public:
  virtual ~CudfFunction() = default;
  virtual ColumnOrView eval(
      std::vector<ColumnOrView>& inputColumns,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr) const = 0;
};

/// Builds a function using the session config. The config is valid only for
/// this call; copy any settings needed after construction (or copy QueryConfig,
/// which holds a single shared_ptr).
using CudfFunctionFactory = std::function<std::shared_ptr<CudfFunction>(
    const std::string& name,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    const core::QueryConfig& config)>;

/// Optional function-specific eligibility check applied after signature
/// matching. Use this for semantic restrictions, including unsupported session
/// settings, that cannot be expressed by a FunctionSignature. Both
/// FunctionExpression::canEvaluate and createCudfFunction apply this filter
/// with the session config. The config is valid only for the call.
using CudfCanEvaluate = std::function<
    bool(const core::TypedExprPtr& expr, const core::QueryConfig& config)>;

/// Optional check that the function's kernel, for `expr`, fails the whole batch
/// on one row's value, e.g. a DECIMAL divide by zero, where Velox CPU fails
/// only if it evaluates that row. Special forms null the rows Velox CPU would
/// skip, which such kernels pass. A function like coalesce can make such a row
/// valid again, so the special form then evaluates the operand with
/// CudfExpression::evalOnRows(); see needsActiveRows().
using CudfFailsOnInvalidRow =
    std::function<bool(const core::TypedExprPtr& expr)>;

/// A CudfFailsOnInvalidRow for a function whose kernel can fail on any call.
inline bool alwaysFailsOnInvalidRow(const core::TypedExprPtr& /*expr*/) {
  return true;
}

/// A function implementation and the signatures and settings it supports.
struct CudfFunctionSpec {
  CudfFunctionFactory factory;
  std::vector<exec::FunctionSignaturePtr> signatures;
  /// If set, this must return true before the factory is selected.
  CudfCanEvaluate canEvaluate;
  /// If unset, the kernel never fails the batch over a single row.
  CudfFailsOnInvalidRow failsOnInvalidRow;
};

/// Registers a function implementation with an optional eligibility predicate.
/// If overwrite is false, returns false when the name is already registered.
/// Otherwise appends the implementation; the first matching registration wins.
bool registerCudfFunction(
    const std::string& name,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite = true,
    CudfCanEvaluate canEvaluate = nullptr,
    CudfFailsOnInvalidRow failsOnInvalidRow = nullptr);

/// Registers the same function implementation under each alias.
void registerCudfFunctions(
    const std::vector<std::string>& aliases,
    CudfFunctionFactory factory,
    const std::vector<exec::FunctionSignaturePtr>& signatures,
    bool overwrite = true,
    CudfCanEvaluate canEvaluate = nullptr,
    CudfFailsOnInvalidRow failsOnInvalidRow = nullptr);

/// Creates a function for the expression and session config. Returns nullptr
/// if no registered function matches the signature and eligibility predicate.
/// The config is valid only for this call; see CudfFunctionFactory.
std::shared_ptr<CudfFunction> createCudfFunction(
    const std::string& name,
    const core::TypedExprPtr& expr,
    memory::MemoryPool* pool,
    const core::QueryConfig& config);

bool registerBuiltinFunctions(const std::string& prefix);

void unregisterFunctions();

/// Turns the GPU casts that follow Presto's rules on or off: the cast from
/// VARCHAR, whose strings CastFunction parses as Presto does, and the cast
/// from TIMESTAMP to VARCHAR, which it prints as Presto does.
/// registerPrestoFunctions() turns them on and registerSparkFunctions() off;
/// unregisterFunctions() turns them off as well.
void setPrestoCastEnabled(bool enabled);

/// A row mask and its count of unset bits. Shared, because the views over the
/// inputs it masks can borrow it.
struct RowMask {
  std::shared_ptr<cuda::device_buffer<cudf::bitmask_type>> bits;
  cudf::size_type unsetCount{0};

  const cudf::bitmask_type* data() const {
    return reinterpret_cast<const cudf::bitmask_type*>(bits->data());
  }
};

class CudfExpression {
 public:
  virtual ~CudfExpression() = default;
  virtual void close() = 0;

  virtual ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) = 0;

  /// Evaluates for a special form that takes this subtree's result only on
  /// \p activeRows and hands it inputs that are NULL on the other rows. A node
  /// that can give a value where an input is NULL, such as coalesce, would
  /// make such a row valid again for the nodes above it, so each one's result
  /// has \p activeRows ANDed back into its null mask. By default, that is done
  /// to the result of eval().
  virtual ColumnOrView evalOnRows(
      std::vector<cudf::column_view> inputColumnViews,
      const RowMask& activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false);
};

/// \p result with \p activeRows ANDed into its null mask. A view is copied
/// first, since the new null mask must outlive this call.
ColumnOrView applyActiveRows(
    ColumnOrView result,
    const RowMask& activeRows,
    cuda::stream_ref stream,
    rmm::device_async_resource_ref mr);

using CudfExpressionPtr = std::shared_ptr<CudfExpression>;

class FunctionExpression : public CudfExpression {
 public:
  /// Builds the function and its child evaluators with the session config.
  static std::shared_ptr<FunctionExpression> create(
      const core::TypedExprPtr& expr,
      const RowTypePtr& inputRowSchema,
      memory::MemoryPool* pool,
      const core::QueryConfig& config);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  /// Hands \p activeRows to each child whose subtree can turn a NULL into a
  /// value, and ANDs it into this node's result if this node can.
  ColumnOrView evalOnRows(
      std::vector<cudf::column_view> inputColumnViews,
      const RowMask& activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

  /// Checks if this operation supports the expression and session config.
  /// Does not recursively check children or retain the config.
  static bool canEvaluate(
      const core::TypedExprPtr& expr,
      const core::QueryConfig& config);

 private:
  /// eval() with \p activeRows null, evalOnRows() otherwise.
  ColumnOrView evaluate(
      std::vector<cudf::column_view> inputColumnViews,
      const RowMask* activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize);

  ColumnOrView evalSubexpression(
      size_t index,
      const std::vector<cudf::column_view>& inputColumnViews,
      const RowMask* activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  static std::unique_ptr<cudf::column> makeStructChildColumn(
      ColumnOrView& structColumn,
      cudf::size_type childIndex,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  core::TypedExprPtr expr_;
  std::shared_ptr<CudfFunction> function_;
  std::vector<std::shared_ptr<CudfExpression>> subexpressions_;
  // Index of the dereferenced field inside its parent ROW for nested
  // FieldAccess/Dereference expressions. -1 for non-nested or non-field
  // expressions.
  int32_t fieldIndex_{-1};

  RowTypePtr inputRowSchema_;

  // What evalOnRows needs, found on its first call so that eval alone does
  // not pay for walking the subtrees.
  struct ActiveRowsPlan {
    // This node can give a value where an input is NULL.
    bool turnsNullValid{false};
    // For each of subexpressions_, its subtree holds such a node.
    std::vector<bool> subexpressionTurnsNullValid;
  };
  std::optional<ActiveRowsPlan> activeRowsPlan_;
};

/// Evaluates AND and OR, handing each operand that can fail only the rows the
/// operands before it leave undecided, so a guard like d <> 0 keeps q / d off
/// the zero rows. The operands that cannot fail run first, so a guard works in
/// either order, as on Velox CPU. Stops once every row is decided.
class ConjunctExpression : public CudfExpression {
 public:
  /// Builds the function and its operand evaluators with the session config.
  static std::shared_ptr<ConjunctExpression> create(
      const core::TypedExprPtr& expr,
      const RowTypePtr& inputRowSchema,
      memory::MemoryPool* pool,
      const core::QueryConfig& config);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  /// Treats the rows outside \p activeRows as decided from the start.
  ColumnOrView evalOnRows(
      std::vector<cudf::column_view> inputColumnViews,
      const RowMask& activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

 private:
  /// eval() with \p activeRows null, evalOnRows() otherwise.
  ColumnOrView evaluate(
      const std::vector<cudf::column_view>& inputColumnViews,
      const RowMask* activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr);

  bool isAnd_{false};
  std::shared_ptr<CudfFunction> function_;
  // The non-constant operands, those that cannot fail first; LogicalFunction
  // inlines the constants.
  std::vector<std::shared_ptr<CudfExpression>> subexpressions_;
  // For each operand in subexpressions_, the input columns to hide the
  // decided rows in: those it reads if it can fail on a row, else none.
  std::vector<std::vector<cudf::size_type>> maskedColumns_;
  // For each operand in subexpressions_, needsActiveRows(): hiding the
  // decided rows in its inputs is not enough, since a node in it can turn
  // them valid again before they reach a kernel that fails on them.
  std::vector<bool> operandNeedsActiveRows_;
};

/// Evaluates IF and single-branch SWITCH, handing each branch that can fail
/// only the rows it supplies, so a fail-fast kernel in one branch does not
/// abort the batch over rows the condition discards.
class ConditionalExpression : public CudfExpression {
 public:
  /// Builds the function and its operand evaluators with the session config.
  static std::shared_ptr<ConditionalExpression> create(
      const core::TypedExprPtr& expr,
      const RowTypePtr& inputRowSchema,
      memory::MemoryPool* pool,
      const core::QueryConfig& config);

  ColumnOrView eval(
      std::vector<cudf::column_view> inputColumnViews,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  /// Limits each branch to the rows of \p activeRows it supplies: a row
  /// outside them can still have a valid condition, computed from inputs that
  /// a node in the condition turned valid.
  ColumnOrView evalOnRows(
      std::vector<cudf::column_view> inputColumnViews,
      const RowMask& activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize = false) override;

  void close() override;

  /// True if the condition is computed, which the branch masks are built from.
  /// A constant or input-reference condition stays on FunctionExpression.
  static bool canEvaluate(
      const core::TypedExprPtr& expr,
      const core::QueryConfig& config);

 private:
  /// eval() with \p activeRows null, evalOnRows() otherwise.
  ColumnOrView evaluate(
      const std::vector<cudf::column_view>& inputColumnViews,
      const RowMask* activeRows,
      cuda::stream_ref stream,
      rmm::device_async_resource_ref mr,
      bool finalize);

  core::TypedExprPtr expr_;
  std::shared_ptr<CudfFunction> function_;
  // The condition followed by the non-constant branches; SwitchFunction
  // inlines the constants.
  std::vector<std::shared_ptr<CudfExpression>> subexpressions_;
  // Whether each branch in subexpressions_[1..] is the THEN branch. Branch
  // positions shift when a constant branch is dropped, so `if(c, 1, x)` keeps
  // only the ELSE branch.
  std::vector<bool> isThenBranch_;
  // For each branch in subexpressions_[1..], the input columns to hide the
  // rows it does not supply in: those it reads if it can fail on a row, else
  // none.
  std::vector<std::vector<cudf::size_type>> maskedColumns_;
  // needsActiveRows() for the condition, which evalOnRows hands its active
  // rows, and for each branch in subexpressions_[1..], which gets the rows it
  // supplies.
  bool conditionNeedsActiveRows_{false};
  std::vector<bool> branchNeedsActiveRows_;
};

/// The evaluator for a special form, a call that, like Velox CPU's ConjunctExpr
/// and SwitchExpr, evaluates some operands only on some rows.
struct CudfSpecialFormSpec {
  /// Builds the evaluator for a call that 'canEvaluate' accepts, if set.
  CudfExpressionEvaluatorCreate create;
  /// If set, this must return true before 'create' is used.
  CudfExpressionEvaluatorCanEvaluate canEvaluate;
  /// Whether the operands can run in any order, as for AND and OR, so that
  /// each one can be narrowed to the rows the others leave undecided.
  /// Otherwise only the operands after the first, e.g. the branches of an IF,
  /// are narrowed.
  bool operandsCommute{false};
};

/// Registers the evaluator for the special forms in `names`. The forms keep
/// their CudfFunction registration, which the evaluator uses to combine the
/// operands, so FunctionExpression still evaluates a call that needs no
/// narrowing.
void registerCudfSpecialForm(
    const std::vector<std::string>& names,
    CudfSpecialFormSpec spec);

/// True if `expr` is a registered special form with an operand that holds a
/// kernel that fails on an invalid row (see CudfFailsOnInvalidRow): any
/// operand of an AND or OR, or an operand after the first otherwise. Such a
/// call must evaluate that operand only on the rows Velox CPU would, so the
/// AST and JIT evaluators, which run every operand over every row, turn it
/// down.
bool needsOperandNarrowing(const core::TypedExprPtr& expr);

/// True if, somewhere in `expr`, a kernel that fails on an invalid row reads a
/// node that can give a value where its input is NULL, such as coalesce or
/// is_null. A special form hides the rows it does not evaluate an operand on
/// as NULL in that operand's inputs, and such a node turns them valid again,
/// so the operand is evaluated with CudfExpression::evalOnRows().
bool needsActiveRows(const core::TypedExprPtr& expr);

/// True if the special-form evaluator registered for `expr` can evaluate it:
/// the call needs narrowing and FunctionExpression can evaluate it. Does not
/// recursively check the operands.
bool canEvaluateSpecialForm(
    const core::TypedExprPtr& expr,
    const core::QueryConfig& config);

/// Builds the special-form evaluator registered for `expr`, which
/// canEvaluateSpecialForm() accepted.
std::shared_ptr<CudfExpression> createSpecialFormExpression(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config);

/// Create a CudfExpression from a TypedExpr, selecting the best evaluator.
/// Does not apply expression-level optimization; callers that need
/// optimization should run expression::optimize at the top-level entry point
/// first.
///
/// `config` is the session query config, used for evaluator eligibility and
/// function construction. It is valid only for this call; evaluators and
/// functions must copy settings they need afterwards (or copy QueryConfig).
std::shared_ptr<CudfExpression> createCudfExpression(
    const core::TypedExprPtr& expr,
    const RowTypePtr& inputRowSchema,
    memory::MemoryPool* pool,
    const core::QueryConfig& config);

/// Plan-time GPU eligibility for a top-level operator expression, as invoked by
/// the OperatorAdapters and the aggregation validators. Optimizes the
/// expression (constant folding and rewrites) with `pool` so the check sees the
/// same form the operator compiles at runtime; e.g. cast(<literal> as DECIMAL)
/// folds to a plain decimal constant that the structural check accepts, rather
/// than a live decimal-target cast that it would reject. Then applies the
/// query-context-dependent fallbacks (a timezone-sensitive date_trunc, and
/// with a session time zone a cast from TIMESTAMP to VARCHAR, under
/// adjust_timestamp_to_session_timezone; a cast from VARCHAR, or from
/// TIMESTAMP to VARCHAR, under legacy_cast; and a cast from VARCHAR to REAL or
/// DOUBLE under cast_string_to_floating_point_lenient_inf_nan, must stay on
/// CPU) and evaluator eligibility, including per-function session checks, on
/// the optimized expression. With a null queryCtx, eligibility uses default
/// settings. When `queryCtx` or `pool` is null, skips optimization and checks
/// `expr` directly.
/// \param pool Leaf pool used for constant folding during optimization,
///             typically the operator's own pool.
bool canExprRunOnGpu(
    const core::TypedExprPtr& expr,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Plan-time GPU eligibility for a join filter: canExprRunOnGpu(), and no CAST
/// from VARCHAR. The GPU precomputes such a cast over every row of a side,
/// where the CPU casts only the pairs the join matches, so a string that spells
/// no value in a row the join never matches would fail only on the GPU. A
/// TRY_CAST gives NULL instead and is fine.
bool canJoinFilterRunOnGpu(
    const core::TypedExprPtr& filter,
    core::QueryCtx* queryCtx,
    memory::MemoryPool* pool);

/// Returns true if 'expr' holds a CAST or TRY_CAST from VARCHAR; with
/// 'floatingPointOnly', one to REAL or DOUBLE.
bool containsCastFromVarchar(
    const core::TypedExprPtr& expr,
    bool floatingPointOnly);

/// Returns true if 'expr' holds a CAST or TRY_CAST from TIMESTAMP to VARCHAR.
bool containsTimestampToVarcharCast(const core::TypedExprPtr& expr);

/// Extract the full field path from a field access / dereference chain.
/// Returns nullopt for non-field expressions.
std::optional<std::vector<std::string>> extractFieldPath(
    const core::TypedExprPtr& expr);

/// Return the set of top-level input field names referenced by the expression.
std::unordered_set<std::string> referencedInputFields(
    const core::TypedExprPtr& expr);

} // namespace facebook::velox::cudf_velox

/*
 * Copyright (c) 2025 OceanBase.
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

#define USING_LOG_PREFIX SQL_ENG
#include "ob_expr_ai_embed.h"
#include "common/json_type/ob_json_base.h"
#include "query/ai/ob_ai_endpoint_resolver.h"
#include "share/rc/ob_server_runtime.h"

using namespace oceanbase::common;
using namespace oceanbase::sql;

namespace oceanbase 
{
namespace sql 
{
namespace {

inline bool is_ai_embed_json_space(char c)
{
  return ' ' == c || '\t' == c || '\n' == c || '\r' == c;
}

// Classify one AI_EMBED content value into a request item.
//  - plain text is forwarded as a string item (unchanged behaviour);
//  - a typed payload (JSON object carrying a supported "type") is forwarded
//    unchanged, so the provider receives the original object;
//  - a typed payload whose value is missing sets `missing`: no request is
//    issued for it and the expression result is NULL.
int classify_ai_embed_content(common::ObIAllocator &allocator, ObString &content,
                              ObAIEmbedInput &input, bool &missing)
{
  int ret = OB_SUCCESS;
  missing = false;
  input.text_ = content;
  input.raw_json_.reset();
  int64_t pos = 0;
  while (pos < content.length() && is_ai_embed_json_space(content[pos])) {
    ++pos;
  }
  if (pos >= content.length() || '{' != content[pos]) {
    // Not a JSON object candidate: plain text.
  } else {
    ObIJsonBase *node = nullptr;
    const int parse_ret = ObAIFuncJsonUtils::get_json_object_form_str(allocator, content, node);
    if (OB_SUCCESS != parse_ret || OB_ISNULL(node)) {
      // Malformed JSON keeps the historical plain-text behaviour.
      ret = OB_SUCCESS;
    } else {
      ObIJsonBase *type_node = ObAIFuncJsonUtils::get_value(node, "type");
      if (OB_ISNULL(type_node) || ObJsonNodeType::J_STRING != type_node->json_type()) {
        // No typed discriminator: plain text.
      } else {
        const ObString type_name = ObAIFuncJsonUtils::string_value(type_node);
        ObString value_key;
        if (type_name == "text") {
          value_key = ObString("text");
        } else if (type_name == "image_uri") {
          value_key = ObString("image_uri");
        } else {
          ret = OB_INVALID_ARGUMENT;
          LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, unsupported typed input type");
        }
        if (OB_SUCC(ret)) {
          ObIJsonBase *value_node = ObAIFuncJsonUtils::get_value(node, value_key);
          if (OB_ISNULL(value_node)
              || ObJsonNodeType::J_STRING != value_node->json_type()
              || ObAIFuncJsonUtils::string_value(value_node).empty()) {
            missing = true;
          } else {
            input.raw_json_ = content;
          }
        }
      }
    }
  }
  return ret;
}

// Read one AI_EMBED content value as text. String arguments are read as-is;
// a JSON argument keeps the internal binary form in its datum, so it is parsed
// and printed back to JSON text before classification and forwarding.
int read_ai_embed_content(ObEvalCtx &ctx, common::ObIAllocator &allocator,
                          const ObExpr &arg_expr, ObDatum &datum, ObString &content)
{
  int ret = OB_SUCCESS;
  ObString raw;
  if (OB_FAIL(ObTextStringHelper::read_real_string_data(
        ctx.exec_ctx_, allocator, datum, arg_expr.datum_meta_,
        arg_expr.obj_meta_.has_lob_header(), raw))) {
    LOG_WARN("failed to read ai_embed content", K(ret));
  } else if (!ob_is_json(arg_expr.datum_meta_.type_)) {
    content = raw;
  } else {
    ObIJsonBase *node = nullptr;
    int parse_ret = ObJsonBaseFactory::get_json_base(&allocator, raw, ObJsonInType::JSON_BIN, node);
    if (OB_SUCCESS != parse_ret) {
      // Some JSON producers hand back text; accept either representation.
      parse_ret = ObJsonBaseFactory::get_json_base(&allocator, raw, ObJsonInType::JSON_TEXT, node);
    }
    if (OB_SUCCESS != parse_ret) {
      ret = parse_ret;
      LOG_WARN("failed to parse typed ai_embed payload", K(ret));
    } else if (OB_ISNULL(node)) {
      ret = OB_ERR_UNEXPECTED;
    } else if (OB_FAIL(ObAIFuncJsonUtils::print_json_to_str(allocator, node, content))) {
      LOG_WARN("failed to print typed ai_embed payload", K(ret));
    }
  }
  return ret;
}

} // namespace

ObExprAIEmbed::ObExprAIEmbed(common::ObIAllocator &alloc)
    : ObFuncExprOperator(alloc, 
                        T_FUN_SYS_AI_EMBED, 
                        N_AI_EMBED, 
                        MORE_THAN_ZERO,
                        NOT_VALID_FOR_GENERATED_COL, 
                        NOT_ROW_DIMENSION) 
{
}

ObExprAIEmbed::~ObExprAIEmbed() 
{
}

int ObExprAIEmbed::calc_result_typeN(ObExprResType &type,
                                     ObExprResType *types_stack,
                                     int64_t param_num,
                                     common::ObExprTypeCtx &type_ctx) const 
{
  UNUSED(type_ctx);
  UNUSED(types_stack);
  int ret = OB_SUCCESS;
  if (OB_UNLIKELY(param_num > 3 || param_num < 2)) {
    ObString func_name_(get_name());
    ret = OB_ERR_PARAM_SIZE;
    LOG_USER_ERROR(OB_ERR_PARAM_SIZE, func_name_.length(), func_name_.ptr());
  } else {
    types_stack[MODEL_IDX].set_calc_type(ObVarcharType);
    types_stack[MODEL_IDX].set_calc_collation_type(CS_TYPE_UTF8MB4_BIN);
    if (ob_is_json(types_stack[CONTENT_IDX].get_type())) {
      // Typed embedding payloads are JSON objects. A JSON argument keeps its
      // internal binary datum and is never cast here: read_ai_embed_content
      // parses it and prints it back to JSON text before classification.
    } else if (ObNullType == types_stack[CONTENT_IDX].get_type()) {
      // A NULL literal carries no type. It evaluates to NULL at runtime and
      // never reaches the model, so no cast is requested here.
    } else if (!ob_is_string_type(types_stack[CONTENT_IDX].get_type())) {
      ret = OB_ERR_INVALID_TYPE_FOR_OP;
    } else {
      types_stack[CONTENT_IDX].set_calc_collation_type(CS_TYPE_UTF8MB4_BIN);
    }
    if (OB_SUCC(ret) && param_num == 3) {
      if (ob_is_integer_type(types_stack[DIM_IDX].get_type())) {
        types_stack[DIM_IDX].set_calc_type(ObIntType);
        types_stack[DIM_IDX].set_precision(10);
        types_stack[DIM_IDX].set_scale(0);
      } else {
        ret = OB_INVALID_ARGUMENT;
        LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, dimension parameter must be an integer, not a decimal or float");
      }
    }
    type.set_varchar();
    type.set_collation_type(CS_TYPE_UTF8MB4_BIN);
    type.set_collation_level(CS_LEVEL_COERCIBLE);
  }
  return ret;
}

int ObExprAIEmbed::eval_ai_embed(const ObExpr &expr, ObEvalCtx &ctx, ObDatum &res) 
{
  INIT_SUCC(ret);
  ObDatum *arg_model_id = nullptr;
  ObDatum *arg_content = nullptr;
  ObDatum *arg_dim = nullptr;
  if (expr.arg_cnt_ == 3 ? OB_FAIL(expr.eval_param_value(ctx, arg_model_id, arg_content, arg_dim))
                         : OB_FAIL(expr.eval_param_value(ctx, arg_model_id, arg_content))) {
  } else if (arg_model_id->is_null() || arg_content->is_null()
             || (OB_NOT_NULL(arg_dim) && arg_dim->is_null())) {
    res.set_null();
  } else {
    ObEvalCtx::TempAllocGuard tmp_alloc_g(ctx);
    
    MultimodeAlloctor temp_allocator(tmp_alloc_g.get_allocator());
    lib::ObMallocHookAttrGuard malloc_guard(lib::ObMemAttr(N_AI_EMBED));
    ObAIFuncExprInfo *info = nullptr;
    share::ObAiModelEndpointInfo resolved_endpoint;
    const share::ObAiModelEndpointInfo *endpoint_info = &resolved_endpoint;
    query::ObIAiEndpointResolver *endpoint_resolver =
        ::oceanbase::share::server_service<::oceanbase::query::ObIAiEndpointResolver>();
    ObString model_id = arg_model_id->get_string();
    ObString content;
    if (OB_FAIL(read_ai_embed_content(ctx, temp_allocator, *expr.args_[CONTENT_IDX],
                                       *arg_content, content))) {
    } else if (model_id.empty() || content.empty()) {
      ret = OB_INVALID_ARGUMENT;
      LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, model id or input is empty");
      res.set_null();
    }
    int64_t dim = 0;
    ObIJsonBase *dim_json = nullptr;
    ObIJsonBase *config = nullptr;
    if (OB_FAIL(ret)) {
    } else if (OB_NOT_NULL(arg_dim)) {
      dim = arg_dim->get_int();
      if (dim <= 0) {
        ret = OB_INVALID_ARGUMENT;
        LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, dimension parameter must be a positive integer");
        res.set_null();
      } else if (OB_FAIL(ObAIFuncJsonUtils::get_json_object(temp_allocator, config))) {
      } else if (OB_FAIL(ObAIFuncJsonUtils::get_json_int(temp_allocator, dim, dim_json))) {
      } else if (OB_FAIL(ObAIFuncJsonUtils::object_set(temp_allocator, config, "dimensions", dim_json))) {
      }
    }
    if (OB_FAIL(ret)) {
    } else if (OB_FAIL(ObAIFuncUtils::get_ai_func_info(temp_allocator, model_id, info))) {
    } else if (OB_ISNULL(endpoint_resolver)) {
      ret = OB_ERR_UNEXPECTED;
    } else if (OB_FAIL(endpoint_resolver->resolve_by_model_name(
                   model_id, temp_allocator, resolved_endpoint))) {
    } else {
      ObAIFuncModel model(temp_allocator, *info, *endpoint_info);
      ObAIEmbedInput input;
      bool missing = false;
      if (OB_FAIL(classify_ai_embed_content(temp_allocator, content, input, missing))) {
        LOG_WARN("failed to classify ai_embed input", K(ret));
      } else if (missing) {
        // A typed payload without a value never reaches the model.
        res.set_null();
      } else {
        ObArray<ObAIEmbedInput> inputs;
        ObArray<ObString> results;
        if (OB_FAIL(inputs.push_back(input))) {
        } else if (OB_FAIL(model.call_dense_embedding_inputs(inputs, config, results))) {
        } else if (results.count() != 1) {
          ret = OB_ERR_UNEXPECTED;
        } else if (OB_FAIL(ObAIFuncUtils::set_string_result(expr, ctx, res, results.at(0)))) {
        }
      }
    }
  }
  return ret;
}

int ObExprAIEmbed::eval_ai_embed_batch(const ObExpr &expr,
                                       ObEvalCtx &ctx,
                                       const ObBitVector &skip,
                                       int64_t batch_size)
{
  INIT_SUCC(ret);
  ObDatumVector result_datums = expr.locate_expr_datumvector(ctx);
  ObBitVector &eval_flags = expr.get_evaluated_flags(ctx);
  ObEvalCtx::TempAllocGuard tmp_alloc_g(ctx);
  MultimodeAlloctor temp_allocator(tmp_alloc_g.get_allocator());
  lib::ObMallocHookAttrGuard malloc_guard(lib::ObMemAttr(N_AI_EMBED));
  bool *processed = nullptr;
  query::ObIAiEndpointResolver *endpoint_resolver =
      ::oceanbase::share::server_service<::oceanbase::query::ObIAiEndpointResolver>();

  for (int64_t i = 0; OB_SUCC(ret) && i < expr.arg_cnt_; ++i) {
    if (OB_FAIL(expr.args_[i]->eval_batch(ctx, skip, batch_size))) {
    }
  }
  ObDatumVector model_datums;
  ObDatumVector content_datums;
  ObDatumVector dim_datums;
  if (OB_FAIL(ret)) {
  } else if (OB_ISNULL(processed = static_cast<bool *>(
                         temp_allocator.alloc(sizeof(bool) * batch_size)))) {
    ret = OB_ALLOCATE_MEMORY_FAILED;
  } else {
    MEMSET(processed, 0, sizeof(bool) * batch_size);
    model_datums = expr.args_[MODEL_IDX]->locate_expr_datumvector(ctx);
    content_datums = expr.args_[CONTENT_IDX]->locate_expr_datumvector(ctx);
    if (expr.arg_cnt_ == 3) {
      dim_datums = expr.args_[DIM_IDX]->locate_expr_datumvector(ctx);
    }
  }

  for (int64_t seed = 0; OB_SUCC(ret) && seed < batch_size; ++seed) {
    if (skip.at(seed) || eval_flags.at(seed) || processed[seed]) {
      continue;
    }
    ObDatum *model_datum = model_datums.at(seed);
    ObDatum *content_datum = content_datums.at(seed);
    ObDatum *dim_datum = expr.arg_cnt_ == 3 ? dim_datums.at(seed) : nullptr;
    if (model_datum->is_null() || content_datum->is_null()
        || (OB_NOT_NULL(dim_datum) && dim_datum->is_null())) {
      processed[seed] = true;
      eval_flags.set(seed);
      result_datums.at(seed)->set_null();
      continue;
    }

    const ObString model_id = model_datum->get_string();
    const int64_t dimension = OB_NOT_NULL(dim_datum) ? dim_datum->get_int() : 0;
    ObArray<int64_t> row_indices;
    ObArray<ObAIEmbedInput> inputs;
    if (model_id.empty()) {
      ret = OB_INVALID_ARGUMENT;
      LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, model id is empty");
    } else if (OB_NOT_NULL(dim_datum) && dimension <= 0) {
      ret = OB_INVALID_ARGUMENT;
      LOG_USER_ERROR(OB_INVALID_ARGUMENT,
                     "ai_embed, dimension parameter must be a positive integer");
    } else {
      for (int64_t row = seed; OB_SUCC(ret) && row < batch_size; ++row) {
        if (skip.at(row) || eval_flags.at(row) || processed[row]
            || model_datums.at(row)->is_null() || content_datums.at(row)->is_null()
            || (expr.arg_cnt_ == 3 && dim_datums.at(row)->is_null())) {
          continue;
        }
        const int64_t row_dimension = expr.arg_cnt_ == 3
            ? dim_datums.at(row)->get_int() : 0;
        if (model_datums.at(row)->get_string() == model_id
            && row_dimension == dimension) {
          ObString content;
          ObAIEmbedInput input;
          bool missing = false;
          if (OB_FAIL(read_ai_embed_content(ctx, temp_allocator, *expr.args_[CONTENT_IDX],
                                            *content_datums.at(row), content))) {
          } else if (content.empty()) {
            ret = OB_INVALID_ARGUMENT;
            LOG_USER_ERROR(OB_INVALID_ARGUMENT, "ai_embed, input is empty");
          } else if (OB_FAIL(classify_ai_embed_content(temp_allocator, content, input, missing))) {
            LOG_WARN("failed to classify ai_embed input", K(ret));
          } else if (missing) {
            // Typed payloads without a value are never sent to the model.
            processed[row] = true;
            eval_flags.set(row);
            result_datums.at(row)->set_null();
          } else if (OB_FAIL(row_indices.push_back(row))) {
          } else if (OB_FAIL(inputs.push_back(input))) {
          } else {
            processed[row] = true;
          }
        }
      }
    }

    ObAIFuncExprInfo *info = nullptr;
    share::ObAiModelEndpointInfo endpoint_info;
    ObIJsonBase *config = nullptr;
    ObIJsonBase *dimension_node = nullptr;
    if (OB_FAIL(ret)) {
    } else if (row_indices.empty()) {
      // Every candidate row of this group was skipped; issue no model request.
    } else if (dimension > 0
               && OB_FAIL(ObAIFuncJsonUtils::get_json_object(temp_allocator, config))) {
    } else if (dimension > 0
               && OB_FAIL(ObAIFuncJsonUtils::get_json_int(
                            temp_allocator, dimension, dimension_node))) {
    } else if (dimension > 0
               && OB_FAIL(ObAIFuncJsonUtils::object_set(
                            temp_allocator, config, "dimensions", dimension_node))) {
    } else if (OB_FAIL(ObAIFuncUtils::get_ai_func_info(temp_allocator, model_id, info))) {
    } else if (OB_ISNULL(endpoint_resolver)) {
      ret = OB_ERR_UNEXPECTED;
    } else if (OB_FAIL(endpoint_resolver->resolve_by_model_name(
                         model_id, temp_allocator, endpoint_info))) {
    } else {
      ObAIFuncModel model(temp_allocator, *info, endpoint_info);
      ObArray<ObString> results;
      if (OB_FAIL(model.call_dense_embedding_inputs(inputs, config, results))) {
      } else if (results.count() != row_indices.count()) {
        ret = OB_INVALID_DATA;
      } else {
        for (int64_t i = 0; OB_SUCC(ret) && i < results.count(); ++i) {
          const int64_t row = row_indices.at(i);
          const ObString &result = results.at(i);
          char *result_buf = expr.get_str_res_mem(ctx, result.length(), row);
          if (OB_ISNULL(result_buf)) {
            ret = OB_ALLOCATE_MEMORY_FAILED;
          } else {
            MEMCPY(result_buf, result.ptr(), result.length());
            result_datums.at(row)->set_string(result_buf, result.length());
            eval_flags.set(row);
          }
        }
      }
    }
  }
  return ret;
}

int ObExprAIEmbed::cg_expr(ObExprCGCtx &expr_cg_ctx, 
                           const ObRawExpr &raw_expr,
                           ObExpr &rt_expr) const 
{
  int ret = OB_SUCCESS;
  // TODO: support schema version match in plan cache for ai func
  // const ObRawExpr *model_key = raw_expr.get_param_expr(0);
  // if (OB_NOT_NULL(model_key)
  //     && (model_key->is_static_scalar_const_expr() || model_key->is_const_expr())
  //     && model_key->get_expr_type() != T_OP_GET_USER_VAR &&
  //     OB_NOT_NULL(expr_cg_ctx.schema_guard_)) {
  //   ObIAllocator *allocator = expr_cg_ctx.allocator_;
  //   ObExecContext *exec_ctx = expr_cg_ctx.session_->get_cur_exec_ctx();
  //   ObObj const_data;
  //   bool got_data = false;
  //   ObAIFuncExprInfo *info = nullptr;
  //   if (OB_ISNULL(allocator)) {
  //     ret = OB_ERR_UNEXPECTED;
  //     LOG_WARN("allocator is null", K(ret));
  //   } else if (OB_FAIL(ObSQLUtils::calc_const_or_calculable_expr(exec_ctx,
  //                                                         model_key,
  //                                                         const_data,
  //                                                         got_data,
  //                                                         *allocator))) {
  //     LOG_WARN("failed to calc offset expr", K(ret));
  //   } else if (!got_data || const_data.is_null()) {
  //   } else if (OB_FAIL(ObAIFuncUtils::get_ai_func_info(*allocator, const_data.get_string(), *expr_cg_ctx.schema_guard_, info))) {
  //     LOG_WARN("failed to get ai func info", K(ret), K(const_data.get_string()));
  //   } else {
  //     rt_expr.extra_info_ = info;
  //   }
  // }

  if (OB_SUCC(ret)) {
    rt_expr.eval_func_ = ObExprAIEmbed::eval_ai_embed;
    rt_expr.eval_batch_func_ = ObExprAIEmbed::eval_ai_embed_batch;
  }
  return ret;
}

} // namespace sql
} // namespace oceanbase

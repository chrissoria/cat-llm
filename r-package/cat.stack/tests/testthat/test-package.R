test_that("exported functions are callable", {
  expect_true(is.function(classify))
  expect_true(is.function(extract))
  expect_true(is.function(explore))
  expect_true(is.function(summarize))
  expect_true(is.function(prompt_tune))
  expect_true(is.function(install_cat_stack))
})

test_that("internal helpers are exported and callable", {
  expect_true(is.function(cat.stack::.strip_quotes))
  expect_true(is.function(cat.stack::.as_py_int))
  expect_true(is.function(cat.stack::.validate_add_other))
  expect_true(is.function(cat.stack::.convert_models))
})

test_that(".strip_quotes removes wrapping quotes", {
  expect_equal(cat.stack::.strip_quotes('"abc"'), "abc")
  expect_equal(cat.stack::.strip_quotes("'abc'"), "abc")
  expect_equal(cat.stack::.strip_quotes("abc"), "abc")
  expect_null(cat.stack::.strip_quotes(NULL))
})

test_that(".validate_add_other accepts valid values, rejects invalid", {
  expect_identical(cat.stack::.validate_add_other(TRUE), TRUE)
  expect_identical(cat.stack::.validate_add_other(FALSE), FALSE)
  expect_identical(cat.stack::.validate_add_other("prompt"), "prompt")
  expect_identical(cat.stack::.validate_add_other("auto"), "auto")
  expect_null(cat.stack::.validate_add_other(NULL))
  expect_null(formals(cat.stack::classify)$add_other)
  expect_error(cat.stack::.validate_add_other("invalid"))
  expect_error(cat.stack::.validate_add_other(1))
})

test_that("classify() formals include the new v1.6.0 params", {
  # If a Python-side parameter is exposed in the R wrapper, the user
  # can pass it. These tests don't call the Python side (no API key
  # required) — they just guard against signature drift between
  # ports.
  fm <- names(formals(classify))
  expect_true("batch_mode"           %in% fm)
  expect_true("batch_poll_interval"  %in% fm)
  expect_true("batch_timeout"        %in% fm)
  expect_true("json_retries"         %in% fm)
  expect_true("json_formatter"       %in% fm)
  expect_true("two_step_classify"    %in% fm)
  expect_true("embedding_tiebreaker" %in% fm)
  expect_true("min_centroid_size"    %in% fm)
})

test_that("classify() defaults align with the Python signature", {
  fm <- formals(classify)
  # Tracks Python `batch_retries: int = 1` (lowered in cat-stack 1.4.1)
  expect_equal(eval(fm$batch_retries), 1L)
  # Tracks Python `json_retries: int = 2`
  expect_equal(eval(fm$json_retries), 2L)
  # Tracks Python `embedding_tiebreaker: bool = False`
  expect_false(eval(fm$embedding_tiebreaker))
  # Three-state Optional[bool] = None — R uses NULL for the auto branch
  expect_null(eval(fm$json_formatter))
  expect_null(eval(fm$two_step_classify))
  # Tracks Python `min_centroid_size: int = 3`
  expect_equal(eval(fm$min_centroid_size), 3L)
})

test_that("summarize() batch_retries default matches Python", {
  fm <- formals(summarize)
  expect_equal(eval(fm$batch_retries), 1L)
})

test_that("every entry point fails clearly when Python is missing", {
  # No Python is started: reticulate's check is replaced.
  local_mocked_bindings(
    py_available = function(initialize = FALSE) FALSE,
    .package = "reticulate"
  )
  old <- cat.stack:::.catstack_env$mod
  assign("mod", NULL, envir = cat.stack:::.catstack_env)
  on.exit(assign("mod", old, envir = cat.stack:::.catstack_env))
  msg <- "Python is not available"
  expect_error(classify("a", c("x", "y"), api_key = "k"), msg)
  expect_error(extract("a", api_key = "k"), msg)
  expect_error(explore("a", api_key = "k"), msg)
  expect_error(summarize("a", api_key = "k"), msg)
  expect_error(prompt_tune("a", c("x", "y"), api_key = "k"), msg)
  expect_error(ensure_ollama_running(auto_start = FALSE), msg)
  expect_error(list_ollama_models(), msg)
  expect_error(check_ollama_model("m"), msg)
  expect_error(pull_ollama_model("m"), msg)
})

test_that("a missing cat-stack Python package gives the install command", {
  local_mocked_bindings(
    py_available = function(initialize = FALSE) TRUE,
    import = function(...) stop("No module named cat_stack"),
    .package = "reticulate"
  )
  expect_error(list_ollama_models(), "install_cat_stack\\(\\)")
})

test_that("schema canaries return their input and warn on a wrong shape", {
  ok <- data.frame(input_data = "a", category_1 = 1L)
  expect_identical(cat.stack::.check_classify_schema(ok), ok)
  expect_warning(cat.stack::.check_classify_schema(data.frame(a = 1)), "category_N")
  expect_warning(cat.stack::.check_extract_schema(list(a = 1)), "top_categories")
  expect_warning(cat.stack::.check_explore_schema(1), "character vector")
  expect_warning(cat.stack::.check_summarize_schema(1), "data.frame")
})

test_that("the JSON-repair packages are never installed without opting in", {
  f <- cat.stack:::.resolve_json_formatter
  local_mocked_bindings(
    py_module_available = function(module) FALSE, .package = "reticulate"
  )
  expect_message(r <- f(NULL, "ollama"), "json_formatter = TRUE")
  expect_false(r)
  expect_message(r <- f(NULL, "auto", list(c("m", "ollama", ""))), "not installed")
  expect_false(r)
  expect_message(r <- f(NULL, "auto", NULL, TRUE), "not installed")
  expect_false(r)
  expect_null(f(NULL, "openai"))
  expect_true(f(TRUE, "ollama"))
  expect_false(f(FALSE, "ollama"))
})

test_that("the fallback stays automatic when its packages are installed", {
  local_mocked_bindings(
    py_module_available = function(module) TRUE, .package = "reticulate"
  )
  expect_null(cat.stack:::.resolve_json_formatter(NULL, "ollama"))
})

.catstack_env <- new.env(parent = emptyenv())

.check_python <- function() {
  if (!reticulate::py_available(initialize = TRUE)) {
    stop(
      "Python is not available. Install Python and configure reticulate:\n",
      "  reticulate::install_python()\n",
      "Then install cat-stack:\n",
      "  cat.stack::install_cat_stack()",
      call. = FALSE
    )
  }
}

.import_cat_stack <- function(module) {
  .check_python()
  tryCatch(
    reticulate::import(module),
    error = function(e) {
      stop(
        "The 'cat-stack' Python package is not installed or could not be loaded.\n",
        "Run: cat.stack::install_cat_stack()\n",
        "(Original error: ", conditionMessage(e), ")",
        call. = FALSE
      )
    }
  )
}

.get_cat_stack <- function() {
  if (is.null(.catstack_env$mod)) {
    .catstack_env$mod <- .import_cat_stack("cat_stack")
  }
  .catstack_env$mod
}

.get_cat_stack_providers <- function() {
  .import_cat_stack("cat_stack._providers")
}

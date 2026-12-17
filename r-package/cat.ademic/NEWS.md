# cat.ademic 0.2.0

* `classify()` follows the Python engine's `add_other` default (`NULL`, was
  `"prompt"`): the model is offered an "Other" category when the list has no
  catch-all, and its column is returned only with `add_other = TRUE`.
* The message shown when the Python package is missing now gives its correct
  PyPI name, `cat-ademic`.

# cat.ademic 0.1.0

* Initial release of the R interface to the Python `catademic` package.
* Domain wrapper around `cat.stack` that adds journal and topic sourcing
  parameters (via OpenAlex) for academic literature analysis.
* Exports `classify()`, `extract()`, `explore()`, and `summarize()`.

# cat.web 0.2.0

* `classify()` follows the Python engine's `add_other` default (`NULL`, was
  `"prompt"`): the model is offered an "Other" category when the list has no
  catch-all, and its column is returned only with `add_other = TRUE`.

# cat.web 0.1.0

* Initial release of the R interface to the Python `catweb` package.
* Domain wrapper around `cat.stack` that adds automatic URL fetching and
  web-context prompt injection (source domain, content type, metadata).
* Exports `classify()`, `extract()`, `explore()`, and `summarize()`.

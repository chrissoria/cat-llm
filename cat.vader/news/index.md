# Changelog

## cat.vader 0.2.0

- [`classify()`](https://christophersoria.com/cat-llm/cat.vader/reference/classify.md)
  follows the Python engine’s `add_other` default (`NULL`, was
  `"prompt"`): the model is offered an “Other” category when the list
  has no catch-all, and its column is returned only with
  `add_other = TRUE`.
- The message shown when the Python package is missing now gives its
  correct PyPI name, `cat-vader`.

## cat.vader 0.1.0

- Initial release of the R interface to the Python `catvader` package.
- Domain wrapper around `cat.stack` adapted for social media data.
- Connects to the Threads API (and other social platform connectors) to
  pull post archives, classify them, and return enriched datasets with
  engagement metrics.
- Exports
  [`classify()`](https://christophersoria.com/cat-llm/cat.vader/reference/classify.md),
  [`extract()`](https://christophersoria.com/cat-llm/cat.vader/reference/extract.md),
  and
  [`explore()`](https://christophersoria.com/cat-llm/cat.vader/reference/explore.md).

# Schema canary for extract() output

Warns when the result does not have the expected shape.

## Usage

``` r
.check_extract_schema(result)
```

## Arguments

- result:

  The converted return value of the Python
  [`extract()`](https://christophersoria.com/cat-llm/cat.stack/reference/extract.md)
  function.

## Value

`result`, unchanged.

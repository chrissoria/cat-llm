# Schema canary for summarize() output

Warns when the result does not have the expected shape.

## Usage

``` r
.check_summarize_schema(result)
```

## Arguments

- result:

  The converted return value of the Python
  [`summarize()`](https://christophersoria.com/cat-llm/cat.stack/reference/summarize.md)
  function.

## Value

`result`, unchanged.

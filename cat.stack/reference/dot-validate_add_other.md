# Validate and normalise the `add_other` argument

The default lives in the Python engine: `NULL` is passed on as `None`,
which cat-stack \>= 2.9.0 reads as "use the default". Older engines read
it as "never add".

## Usage

``` r
.validate_add_other(add_other)
```

## Arguments

- add_other:

  `NULL`, `"auto"`, `TRUE`, `FALSE`, or `"prompt"`.

## Value

The validated value (unchanged if already valid).

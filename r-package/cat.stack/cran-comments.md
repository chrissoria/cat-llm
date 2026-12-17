## Submission

This is a new submission.

## Test environments

* local: macOS (aarch64), R 4.2.3, with and without a Python installation
* win-builder: R-devel (2026-12-16 r91107) and R-release (4.6.2)
* R-universe: Linux and Windows with R-devel and R-release, Windows with R-oldrel,
  and macOS with R-release and R-oldrel

## R CMD check results

0 errors | 0 warnings | 1 note

* New submission. The words flagged as possibly misspelled in DESCRIPTION are
  correct: "Soria" is the author's surname, and "codebook" is a standard term in
  survey research.

## Notes for the reviewer

* The package is an interface to the 'Python' package 'cat-stack', connected
  through 'reticulate'. Nothing is installed or downloaded when the package is
  installed, loaded, checked or tested. `install_cat_stack()` installs the
  'Python' package, and only when the user calls it. `classify()` downloads
  an optional repair model and its 'Python' packages only when the user sets
  `json_formatter = TRUE` or agrees to a prompt. It downloads a local model only
  with `auto_download = TRUE` or after a prompt.
* Examples are in `\dontrun{}` because none of them can run on a check machine.
  They need the 'Python' backend and, depending on the function, an API key for a
  paid service, a running 'Ollama' server, or answers from the user. One installs
  software.
* Every function stops with an informative message when 'Python' or the 'Python'
  package is missing. The tests cover this without starting 'Python'.
* Functions write a file only when the user supplies a file name.
* Functions whose names start with a dot are exported for the author's related
  packages, such as 'cat.survey', and are documented as internal.

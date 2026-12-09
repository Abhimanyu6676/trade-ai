# Breakdown rules

Breakdown rules for large function into smaller parts, each with a single responsibility, are functional decomposition and modularization (guided by the Single Responsibility Principle).
Depending on the exact context, a few related rules also apply:

- `Functional Decomposition`: Breaking down a complex process or large function into smaller, simpler sub-functions that each handle one specific task.

- `Single Responsibility Principle (SRP)`: A core software design rule stating that every function, module, or class should have only one job or reason to change.

- `Extract Method / Extract Function`: The specific refactoring technique used to take a block of code out of a large function and turn it into its own well-named helper function.

- `Pipelining (or Function Composition)`: When those small functions represent sequential "stages" where the output of one step becomes the input for the next.

- `Generators (for large data)`: If your stages process huge datasets, using yield instead of return turns your decomposed functions into a memory-efficient generator pipeline.
# BugSense AI: project context

Project: given a failing C++ competitive programming solution, predict the bug category, locate suspicious lines, and explain the fix. Training data comes from validated bug injection into correct C++ solutions; evaluation includes real wrong submissions.

Rules:
- Language for the pipeline: Python 3.10+; analyzed code: C++17.
- Windows, cmd. Virtual environment in .venv. Run tests with: python -m pytest -v
- Data layout: data/correct/<problem>/sol_XX.cpp, data/generators/<problem>.py (each exposes generate() returning an input string), data/real/pairs/<id>/wrong.cpp and accepted.cpp
- Bug categories (mutually exclusive): off_by_one, incorrect_operator, array_indexing, integer_overflow, missing_reset, wrong_variable
- Never train on or tune using data/real/. Split datasets by problem, never by individual program.
- A mutant is kept only if it compiles and its output differs from the original on at least one random input.
- Untrusted C++ must always run with a timeout and, in the final app, inside Docker.
- Write small functions with type hints and docstrings, and add a pytest test for every new module.
- Do not add new dependencies without saying so.
"""Module execution hook for `python -m dive_llms`."""

from dive_llms.cli import main

if __name__ == "__main__":
    raise SystemExit(main())

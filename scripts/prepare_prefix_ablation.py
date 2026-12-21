#!/usr/bin/env python3
from arabic_t2v.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["prepare-ablation", *__import__("sys").argv[1:]]))

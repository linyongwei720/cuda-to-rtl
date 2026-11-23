# LLVM Backend Teaching Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Explain the actual Warp32 LLVM backend integration and make three compiler-internal stages inspectable by beginners.

**Architecture:** Add a linked teaching chapter grounded in the imported engine source, plus real MIR body excerpts and a small inspection command. Preserve the engine and existing CUDA/RTL behavior.

**Tech Stack:** Markdown, Python standard library, LLVM 20.1.8 llc, Windows/WSL (same SDK as the existing lesson).

## Tasks

1. Audit registration, Triple/intrinsic patches, TableGen, TargetMachine, lowering, instruction selection, allocation hooks, pseudo expansion, and assembly printing against engine sources.
2. Add scripts/inspect-backend.py to export finalize-isel, virtregrewriter, and postrapseudos MIR with stage-specific semantic checks and a FAIL-first report. Record excerpts and hashes without machine-local paths.
3. Add docs/08-llvm-backend.md with concrete examples from vector add, source links, build/runtime registration boundaries, memory ordering, ABI, and troubleshooting. Link it from README and related chapters.
4. Run the inspection entry point with the existing pinned SDK, check documentation links and saved snippets, review changes, commit, and push to the existing user-authorized repository.

Scope: no engine implementation changes and no clean LLVM rebuild. Existing full CUDA/RTL validation remains applicable to the unchanged implementation; the added checks validate the new inspection route.

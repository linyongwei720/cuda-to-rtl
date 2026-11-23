# CUDA to RTL Teaching Repository Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a beginner-friendly, independently cloned teaching repository demonstrating CUDA vector add through typed AST, Warp32 LLVM IR, assembly, machine image, runtime, and actual RTL simulation.

**Architecture:** Keep lesson material and reproducible snapshots in examples/ and docs/. Import a bounded Warp32 engine snapshot under engine/ so the original directory relationships remain valid. Provide a lightweight image-to-RTL route and a Windows/WSL full CUDA compilation route with explicit prerequisites.

**Tech Stack:** Python standard library, PowerShell 7, Icarus Verilog, WSL Ubuntu 24.04, pinned LLVM/Clang 20.1.8 with the Warp32 target.

## Task 1: Import the bounded execution and compiler dependencies

- Create engine/{compiler,tools,runtime,rtl,tb,scripts} from the existing project.
- Preserve file contents and license notices; record relative paths and SHA256 values.
- Include only the single-warp legacy RTL slice used by this lesson. Retained compiler utility imports do not imply support for other configurations.
- Copy the exact source/IR/assembly/hex/ABI snapshot used in the conversation.
- Verify every recorded import and snapshot hash.

## Task 2: Add entry points

- Create scripts/lesson.py with check, rtl, and cuda commands.
- check: validate snapshot hashes, assembler output, required sources, and local Markdown links.
- rtl: independently prepare n-element normal/overflow input and expected RAM, run real Icarus RTL, preserve logs and reports, check physical lane read/write counts.
- cuda: compile the CUDA source through the imported engine and execute its host runtime against RTL.
- Create a PowerShell toolchain setup wrapper using a dedicated Linux root.
- Validate n=1/32/37/65/96 plus normal/overflow input. Exercise a corrupted expected result or program and require failure.

## Task 3: Write the course

- README.md: prerequisites, three entry paths, directory tree, actual data flow, output interpretation, and limitations.
- docs/00-start.md through docs/07-exercises.md and glossary.md: concepts, CUDA host/device split, exact IR, all 31 assembly lines, RTL timing and address routing, runtime, toolchain setup, exercises.
- examples/vector_add/annotated.s: all real assembly instructions with explanations; keep the immutable snapshot separate.
- docs/validation.md: record actual commands, test scope, and relative evidence paths. Do not equate replaying a snapshot with recompiling CUDA or a toolchain rebuild.

## Task 4: Verify and publish

- Run static checks, two-input RTL tests at boundary lengths, and a fresh CUDA compilation using the available pinned SDK.
- Confirm a failed verification cannot be reported as PASS.
- Review staged files for generated output, absolute local paths, credentials, and excessive dependencies.
- Commit the complete reviewed project and push to the user-specified empty Gitee repository without force.

Execution is authorized by the user's request. Work proceeds in this new repository; no subagents or original-project modifications are needed.

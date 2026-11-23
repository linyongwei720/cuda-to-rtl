"""Run inside WSL; validate the pinned LLVM source/build and exercise its tools."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def run(args):
    completed = subprocess.run([str(x) for x in args], text=True, capture_output=True)
    if completed.returncode:
        raise RuntimeError(f"Command failed ({completed.returncode}): {args}\n"
                           f"{completed.stdout}{completed.stderr}")
    return completed.stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="")
    parser.add_argument("--lock", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    root = Path(args.root) if args.root else Path.home() / "warp32-toolchain" / "llvm-20.1.8"
    source, build = root / "source", root / "build"
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "root": str(root), "llvm_commit": lock["llvm_commit"]}
    try:
        marker = source / ".warp32-source-sha256"
        if not marker.is_file() or marker.read_text().strip() != lock["source_sha256"]:
            raise RuntimeError(f"Missing or mismatched pinned source identity: {marker}")
        cache = (build / "CMakeCache.txt").read_text()
        for setting in ("CMAKE_BUILD_TYPE:STRING=Release", "LLVM_ENABLE_ASSERTIONS:BOOL=ON"):
            if setting not in cache:
                raise RuntimeError(f"CMake configuration missing: {setting}")
        result["tools"] = {}
        for name in ("llvm-config", "llc", "llvm-tblgen", "FileCheck", "llvm-as"):
            binary = build / "bin" / name
            if not binary.is_file():
                raise RuntimeError(f"Missing LLVM tool: {binary}; run bootstrap-llvm.sh first")
            version = run([binary, "--version"])
            if lock["llvm_version"] not in version:
                raise RuntimeError(f"Unexpected {name} version: {version}")
            result["tools"][name] = {"path": str(binary), "version": version}
        result["host"] = {tool: run([tool, "--version"]).splitlines()[0]
                          for tool in ("g++", "cmake", "ninja", "python3")}
        result["targets"] = run([build / "bin/llvm-config", "--targets-built"])
        result["assertion_mode"] = run([build / "bin/llvm-config", "--assertion-mode"])
        if result["assertion_mode"] != "ON":
            raise RuntimeError("Built LLVM libraries do not have assertions enabled")
        with tempfile.TemporaryDirectory(prefix="warp32-llvm-smoke-") as temp:
            temp = Path(temp)
            td = temp / "smoke.td"
            td.write_text('class Op<int N> { int Opcode = N; }\ndef ADD : Op<2>;\n')
            generated = run([build / "bin/llvm-tblgen", td])
            if "def ADD" not in generated or "Opcode = 2" not in generated:
                raise RuntimeError("TableGen did not evaluate the target record")
            ir = temp / "smoke.ll"
            ir.write_text('define i32 @add(i32 %a, i32 %b) {\n'
                          'entry:\n  %r = add i32 %a, %b\n  ret i32 %r\n}\n')
            run([build / "bin/llvm-as", ir, "-o", temp / "smoke.bc"])
            assembly = temp / "smoke.s"
            run([build / "bin/llc", "-mtriple=riscv32", "-verify-machineinstrs",
                 temp / "smoke.bc", "-o", assembly])
            checks = temp / "checks.txt"
            checks.write_text("CHECK-LABEL: add:\nCHECK: add a0, a0, a1\nCHECK: ret\n")
            run([build / "bin/FileCheck", checks, "--input-file=" + str(assembly)])
            # Ensure FileCheck really rejects incorrect expectations.
            checks.write_text("CHECK: WARP32_INTENTIONALLY_MISSING\n")
            negative = subprocess.run([str(build / "bin/FileCheck"), str(checks),
                                       "--input-file=" + str(assembly)], capture_output=True)
            if negative.returncode != 1:
                raise RuntimeError(f"FileCheck negative control returned {negative.returncode}, expected mismatch=1")
            cpp = temp / "smoke.cpp"
            cpp.write_text('#include "llvm/IR/LLVMContext.h"\n'
                           '#include "llvm/IR/Module.h"\n'
                           '#include "llvm/IR/IRBuilder.h"\n'
                           '#include "llvm/IR/Verifier.h"\n'
                           'int main() { llvm::LLVMContext c; llvm::Module m("smoke",c);\n'
                           'auto *t=llvm::FunctionType::get(llvm::Type::getVoidTy(c),false);\n'
                           'auto *f=llvm::Function::Create(t,llvm::Function::ExternalLinkage,"k",m);\n'
                           'llvm::IRBuilder<> b(llvm::BasicBlock::Create(c,"entry",f));\n'
                           'b.CreateRetVoid(); return llvm::verifyModule(m); }\n')
            config = build / "bin/llvm-config"
            flags = shlex.split(run([config, "--cxxflags"]))
            links = shlex.split(run([config, "--ldflags", "--libs", "core", "support", "--system-libs"]))
            result["llvm_cxxflags"] = flags
            result["llvm_link_flags"] = links
            run(["g++", *flags, "-std=c++17", cpp, "-o", temp / "llvm-api-smoke", *links])
            run([temp / "llvm-api-smoke"])
        result["checks"] = ["pinned source identity", "tool versions", "Release/assertions",
                            "TableGen record", "IR assembly", "RISCV llc code generation",
                            "FileCheck positive/negative", "C++ LLVM API compile/link/run"]
        result["status"] = "PASS"
        print(f"PASS: LLVM {lock['llvm_version']} at {build}")
        for check in result["checks"]:
            print(f"  PASS: {check}")
    except Exception as error:
        result["error"] = str(error)
        print(f"FAIL: {error}", file=sys.stderr)
    report.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

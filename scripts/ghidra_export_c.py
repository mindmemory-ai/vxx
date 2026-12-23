# ghidra_export_c.py - Ghidra headless post-script (Jython).
# @category Decompile
# Exports decompiled C (arg[0]) and disassembly (arg[1]) for every function.
from ghidra.app.decompiler import DecompInterface
from ghidra.util.task import ConsoleTaskMonitor

args = getScriptArgs()
if len(args) < 1:
    raise RuntimeError("usage: ghidra_export_c.py <c_output> [asm_output]")
c_out = args[0]
asm_out = args[1] if len(args) > 1 else None

program = getCurrentProgram()
fm = program.getFunctionManager()
listing = program.getListing()
decomp = DecompInterface()
decomp.openProgram(program)
monitor = ConsoleTaskMonitor()

c_chunks = []
asm_chunks = []
for func in fm.getFunctions(True):
    name = func.getName()
    res = decomp.decompileFunction(func, 60, monitor)
    if res is not None and res.decompileCompleted():
        c_chunks.append("// === function: %s ===\n" % name)
        c_chunks.append(res.getDecompiledFunction().getC())
        c_chunks.append("\n")
    asm_chunks.append("// === function: %s ===\n" % name)
    it = listing.getInstructions(func.getBody(), True)
    while it.hasNext():
        asm_chunks.append(str(it.next()) + "\n")
    asm_chunks.append("\n")

with open(c_out, "wb") as f:
    f.write("\n".join(c_chunks).encode("utf-8", "replace"))
if asm_out:
    with open(asm_out, "wb") as f:
        f.write("\n".join(asm_chunks).encode("utf-8", "replace"))

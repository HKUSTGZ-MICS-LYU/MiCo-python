import spinal.core._
import spinal.lib.bus.tilelink.BusParameter
import vexiiriscv.soc.mico.{TilelinkVpuCfuFiber, VpuCfu, VpuCfuParameter}

// Standalone, synthesis-only top. The SoC runner uses the same 64-bit bus,
// 32-bit CPU and source-ID sizing. No simulation-only ports or test logic.
object VpuGen extends App {
  require(args.length == 5 || (args.length == 6 && args.last == "pipe"), "VpuGen OUT MODE VLEN MAC REGS [pipe]")
  val Array(out, mode, length, mac, regs) = args.take(5)
  require(Set("legacy", "async", "score", "chain", "both")(mode))
  val p = VpuCfuParameter(vlen = length.toInt, xlen = 64, maclen = mac.toInt,
    vregs = regs.toInt, computePipe = args.length == 6, asyncLoad = mode == "async",
    scoreboard = mode == "score" || mode == "both", chaining = mode == "chain" || mode == "both")
  val bus = BusParameter.simple(addressWidth = 32, dataWidth = 64, sizeBytes = 8,
    sourceWidth = log2Up(p.pendingSize))
  SpinalConfig(targetDirectory = out).generateVerilog(new VpuCfu(
    TilelinkVpuCfuFiber.getCfuBusParameters(), bus, p))
}

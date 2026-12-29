import java.io.File
import net.fornwall.jelf.ElfSegment
import spinal.core._
import spinal.core.fiber.Fiber
import spinal.core.sim._
import spinal.lib.bus.tilelink.sim.{MemoryAgent, TransactionA}
import spinal.lib.com.uart.sim.{UartDecoder, UartEncoder}
import spinal.lib.misc.Elf
import spinal.lib.sim.SparseMemory
import vexiiriscv.soc.mico.{MiCoSoc, MiCoSocParam}
import vexiiriscv.test.WhiteboxerPlugin

// Same CPU, caches and off-chip memory agent for the two custom-0 decoders.
// The VPU reads its operands as a TileLink master, not from the CPU's GPRs.
object CactusSocSim extends App {
  val mode = args(0)
  val limit = args(2).toLong
  require(Set("simd", "cfu")(mode) && limit > 0)
  val cfu = mode == "cfu"
  val image = new Elf(new File(args(1)), 32)
  val elf = image.elf
  def u32(v: Long): Long = v & 0xffffffffL
  require(image.fBytes(4) == 1 && image.fBytes(5) == 1 && elf.e_machine == 243 &&
    (elf.e_flags & 6) == 2 && u32(elf.e_entry) == 0x80000000L, "expected RV32F ELF")
  val segments = (0 until elf.e_phnum).map(elf.getProgramHeader).filter(_.p_type == ElfSegment.PT_LOAD)
  val regions = Seq((0x80000000L, 256L << 10), (0x82000000L, 64L << 20))
  require(segments.size == 2 && segments.zip(regions).forall { case (seg, (base, size)) =>
    u32(seg.p_vaddr) == base && seg.p_paddr == seg.p_vaddr && u32(seg.p_memsz) <= size &&
      u32(seg.p_filesz) <= u32(seg.p_memsz)
  }, "expected SPRAM=1 with 256 KiB code and up to 64 MiB data")
  def symbol(name: String): Long = {
    require(image.getELFSymbol(name) != null, s"missing $name")
    u32(image.getSymbolAddress(name))
  }
  val pass = symbol("pass")
  val fail = symbol("fail")
  require(pass != fail && Seq(pass, fail).forall(addr => addr >= 0x80000000L && addr < 0x80040000L))
  if (cfu) require(symbol("__mico_cfu_vlen") == 128, "expected OPT=cfu VLEN=128")
  else require(image.getELFSymbol("__mico_cfu_vlen") == null, "expected OPT=simd")

  val p = new MiCoSocParam
  val common = "--xlen 32 --with-rvc --with-rvm --with-rva --with-rvf --with-late-alu " +
    "--allow-bypass-from 0 --div-radix 4 --with-btb --performance-counters 0 " +
    "--lsu-l1 --fetch-l1 --ram-kbytes 256 --sparse-mem --sparse-mem-lat 4 "
  val unit = if (cfu) "--mico-vpu --mico-vpu-len 128 --mico-vpu-width 128 --mico-vpu-bus-width 64"
             else "--mico --mico-width 32"
  require(new scopt.OptionParser[Unit]("CactusSocSim") {
    p.addOptions(this)
  }.parse((common + unit).split(" "), ()).nonEmpty)
  p.legalize()
  require(p.useMiCoVpu == cfu && p.vexii.withCfu == cfu && p.vexii.withMiCo != cfu)
  println(s"MiCoSoc $common$unit")

  val baud = 1000000
  class TestSoc extends MiCoSoc(p) {
    system.peripheral.uart.config.initConfig.baudrate = baud
    Fiber patch {
      system.ram.thread.logic.mem.simPublic()
      // Match MiCoSocSim: do not start with a randomly released reset.
      socCtrl.debug.fiber.get.buffer.buffers.foreach(_.simInit(True))
      socCtrl.system.fiber.get.buffer.buffers.foreach(_.simInit(True))
    }
  }
  val sim = SimConfig.withTimeSpec(1 ns, 1 ps).withVerilator
  sim.compile(new TestSoc).doSimUntilVoid("cactus", seed = 42) { dut =>
    val ctrl = dut.socCtrl
    ctrl.systemClk #= false
    ctrl.asyncReset #= false
    sleep(1 ns)
    ctrl.asyncReset #= true
    sleep(1 ns)
    ctrl.systemClkCd.forkStimulus()
    delayed(100 ns)(ctrl.asyncReset #= false)
    val uart = dut.system.peripheral.uart.logic.uart
    val period = hzToLong(baud Hz)
    UartDecoder(uartPin = uart.txd, baudPeriod = period)
    UartEncoder(uartPin = uart.rxd, baudPeriod = period)
    val mem = SparseMemory(seed = 0, randOffset = 0x82000000L)
    val agent = new MemoryAgent(dut.system.sparseMemPort.node.bus, ctrl.system.cd,
      seed = 0, randomProberFactor = 0.0f, memArg = Some(mem))(null) {
      override def delayOnA(a: TransactionA) = ctrl.system.cd.waitSampling(p.sparseMemLat)
    }
    agent.driver.driver.setFactor(1.0f)
    image.load(mem, 0x82000000L)
    image.load(dut.system.ram.thread.logic.mem, 0x80000000L, true)

    val ports = dut.system.cpu.logic.core.host[WhiteboxerPlugin].logic.get.commits.ports
    var cycles, retired, config, loads, dots, simd, planes = 0L
    var done = false
    ctrl.system.cd.onSamplings {
      if (!done) {
        cycles += 1
        if (cycles > limit) simFailure(s"timeout after $limit cycles")
        for (port <- ports if port.valid.toBoolean) {
          retired += 1
          val pc = u32(port.pc.toLong)
          val insn = u32(port.uop.toLong)
          if ((insn & 127) == 11) {
            (insn & 0xfe00707fL) match {
              case 0x200bL if cfu => config += 1
              case 0x400bL if cfu => loads += 1
              case 0x100bL if cfu => dots += 1
              case 0x0200400bL if !cfu => simd += 1
              case 0x0200700bL if !cfu => planes += 1
              case _ => simFailure(f"unexpected custom-0 0x$insn%08x")
            }
          }
          if (pc == fail) simFailure("software failure")
          if (pc == pass && !done) {
            done = true
            val active = if (cfu) config > 0 && loads > 0 && dots > 0 else simd + planes > 0
            if (!active) simFailure("no matching accelerator activity")
            // Drain UART without counting the terminal loop in reported cycles.
            delayed(period * 1024) {
              val extra = if (planes == 0) "" else s" DOTP8x1=$planes"
              println(s"\nSOC_COMMITS mode=$mode cycles=$cycles retired=$retired CONFIG=$config LOAD=$loads VDOT=$dots DOTP8x8=$simd$extra")
              simSuccess()
            }
          }
        }
      }
    }
  }
  println("CACTUS_SOC_RTL_PASS")
}

import net.fornwall.jelf.ElfSegment
import scala.collection.mutable.ArrayBuffer
import spinal.core._
import spinal.core.sim._
import spinal.lib.misc.Elf
import spinal.lib.system.tag.PmaRegion
import vexiiriscv.{ParamMiCo, ParamSimple, VexiiRiscv}
import vexiiriscv.execute.MiCoMultiCyclePlugin
import vexiiriscv.execute.lsu.{LsuL1Plugin, LsuL1TlPlugin}
import vexiiriscv.test.WhiteboxerPlugin
import vexiiriscv.tester.TestOptions

// Stock TestBench constructs ParamSimple and a fixed 2 GiB RAM map. Instead
// use the hardware's ParamMiCo, native L1 interface and TestOptions testbench.
object CactusSim extends App {
  val param = new ParamMiCo
  val regions = ArrayBuffer.empty[PmaRegion]
  val opts = new TestOptions {
    override def test(dut: VexiiRiscv, onTrace: (=> Unit) => Unit): Unit = {
      super.test(dut, onTrace)
      // Observe *committed* instructions, not occurrences in the ELF. This
      // core has no other custom-0 plugin. MiCo uses funct7=8/A, funct3=4..7.
      val counts = Array.fill[Long](4, 4)(0L)
      dut.host[WhiteboxerPlugin].logic.get.commits.ports.foreach { port =>
        val valid = port.valid
        val uop = port.uop
        dut.clockDomain.onSamplings {
          if (valid.toBoolean) {
            val insn = uop.toLong
            if ((insn & 0x407fL) == 0x400bL) {
              val f7 = ((insn >>> 25) & 127).toInt
              val a = Integer.numberOfTrailingZeros(f7)
              val w = ((insn >>> 12) & 3).toInt
              if (f7 == (1 << a) && a <= w) counts(a)(w) += 1
            }
          }
        }
      }
      onSimEnd {
        val detail = for (a <- 0 until 4; w <- a until 4 if counts(a)(w) > 0)
          yield s"DOTP${8 >> a}x${8 >> w}=${counts(a)(w)}"
        println(s"MICO_COMMITS=${counts.map(_.sum).sum} ${detail.mkString(" ")}")
      }
    }
  }
  require(new scopt.OptionParser[Unit]("CactusSim") {
    param.addOptions(this)
    ParamSimple.addOptionRegion(this, regions)
    opts.addOptions(this)
  }.parse(args, ()).nonEmpty)
  require(param.withMiCo && !param.withBitNet && param.xlen == 32 && param.micoWidth == 32)
  require(opts.elfs.size == 1 && opts.withProbe && !opts.withRvlsCheck && opts.passAfter.isEmpty)

  // TestOptions uses the ELF symbols to detect software pass/fail. Refuse
  // stripped or incompatible input rather than waiting for a long timeout.
  val image = new Elf(opts.elfs.head, 32)
  val elf = image.elf
  require(image.fBytes(4) == 1 && image.fBytes(5) == 1 && elf.e_machine == 243 &&
    (elf.e_flags & 6) == 2, "expected little-endian RISC-V ELF32, single-float ABI")
  require((elf.e_entry & 0xffffffffL) == 0x80000000L, "expected entry point 0x80000000")
  for (sym <- Seq("pass", "fail")) require(image.getELFSymbol(sym) != null, s"missing symbol: $sym")
  val loads = (0 until elf.e_phnum).map(elf.getProgramHeader).filter(_.p_type == ElfSegment.PT_LOAD)
  require(loads.nonEmpty && loads.forall { p =>
    val addr = p.p_vaddr & 0xffffffffL
    addr >= 0x80000000L && addr + (p.p_memsz & 0xffffffffL) <= 0x84000000L && p.p_paddr == p.p_vaddr
  }, "expected in-place PT_LOAD segments inside the 64 MiB RAM")

  println(s"VexiiRiscv ${param.getName()}")
  regions.foreach(p => println(s"PMA ${p.mapping}, main=${p.isMain}, exe=${p.isExecutable}"))
  val compiled = SpinalSimConfig().withTestFolder.withVerilator.compile {
    val plugins = param.plugins()
    require(plugins.exists(_.isInstanceOf[MiCoMultiCyclePlugin]))
    val l1 = plugins.collectFirst { case cache: LsuL1Plugin => cache }.get
    l1.ackIdWidth = 8
    l1.probeIdWidth = log2Up(l1.writebackCount)
    plugins += new LsuL1TlPlugin
    ParamSimple.setPma(plugins, regions)
    VexiiRiscv(plugins)
  }
  opts.test(compiled)
  println("CACTUS_RTL_PASS")
}

import scala.collection.mutable
import scala.util.Random
import spinal.core._
import spinal.core.sim._
import spinal.lib.bus.tilelink.{BusParameter, Opcode}
import vexiiriscv.soc.mico.{TilelinkVpuCfuFiber, VpuCfu, VpuCfuParameter}

/** Drive the VPU directly. Unlike an in-order RAM model, this responder can
  * hold back a single beat while other GETs (including later loads) complete.
  * The reference is the sequential instruction stream, not the arrival order.
  */
object VpuHazards extends App {
  val Dot = 1; val Config = 2; val Load = 4
  case class Cmd(op: Int, a: Int, b: Int, addr: Long = 0, data: BigInt = 0, late: Int = -1)
  case class Beat(c: Cmd, index: Int, due: Int)
  case class Reply(c: Cmd, result: Int, bOffset: Int, var slices: Int = 0)

  def run(spec: String): Unit = {
    val parts = spec.split(":")
    require(parts.length >= 4, "mode:vlen:maclen:vregs[:pipe][:fast][:ff]")
    val mode = parts.head
    val Array(vlen, mac, regs) = parts.slice(1, 4).map(_.toInt)
    require(Set("legacy", "async", "score", "chain", "both")(mode))
    require(parts.drop(4).forall(Set("pipe", "fast", "ff")))
    val async = mode != "legacy"
    val score = mode == "score" || mode == "both"
    val chain = mode == "chain" || mode == "both"
    val p = VpuCfuParameter(vlen = vlen, xlen = 64, maclen = mac, vregs = regs,
      computePipe = parts.contains("pipe"), noWaitCompute = parts.contains("fast"),
      rfRam = !parts.contains("ff"), asyncLoad = mode == "async", scoreboard = score, chaining = chain)
    val beats = vlen / 64
    val slices = vlen / mac
    val bp = BusParameter.simple(addressWidth = 32, dataWidth = 64, sizeBytes = 8,
      sourceWidth = log2Up(p.pendingSize))
    class Harness extends VpuCfu(TilelinkVpuCfuFiber.getCfuBusParameters(), bp, p) {
      compute.sel.simPublic()
    }

    SimConfig.withVerilator.workspaceName("vpu-" + spec.replace(':', '-')).compile(new Harness)
        .doSim("hazards", seed = 42) { dut =>
      val bus = dut.io.bus; val a = dut.io.dBus.a; val d = dut.io.dBus.d
      val clock = dut.clockDomain
      clock.forkStimulus(10)
      bus.cmd.valid #= false
      bus.cmd.state_index #= 0
      bus.cmd.inputs(1) #= 0
      bus.rsp.ready #= true // CfuPlugin consumes rsp as a Flow.
      a.ready #= false
      d.valid #= false
      d.opcode #= Opcode.D.ACCESS_ACK_DATA
      d.param #= 0
      d.size #= 3
      d.denied #= false
      d.corrupt #= false
      clock.waitSampling(5)

      val rng = new Random(42)
      val program = mutable.ArrayBuffer.empty[Cmd]
      val types = for (x <- List(8, 4, 2, 1); y <- List(8, 4, 2, 1) if y <= x) yield (x, y)
      def cfg(x: Int, y: Int): Unit = program += Cmd(Config, x, y)
      def dot(i: Int, j: Int): Unit = program += Cmd(Dot, i, j)
      def load(r: Int, late: Int = -1, data: BigInt = BigInt(vlen, rng)): Unit = {
        // All bases are beat-aligned, not necessarily vector-aligned.
        program += Cmd(Load, 15, r, 0x82000000L + program.size * (vlen / 8 + 8), data, late)
      }
      cfg(8, 8)
      for (i <- 0 until regs) load(i, 0)
      cfg(8, 8) // Drains all prior loads before a change of precision.
      load(1, beats - 1); dot(0, 1); dot(0, 1) // RAW, missing final slice
      load(0, 0); dot(0, 1) // RAW, late first beat
      load(1, 0); load(1, beats - 1); dot(1, 0) // WAW, then RAW
      load(regs - 1, 0); dot(0, if (regs > 2) 1 else 0) // Unrelated dot
      dot(0, regs - 1)
      cfg(1, 1); load(0, data = 0); load(1, data = (BigInt(1) << vlen) - 1)
      dot(0, 1); dot(1, 1)
      for ((x, y) <- types) {
        cfg(x, y)
        load(1, beats - 1)
        for (i <- 0 to x / y) { load(0, i % beats); dot(0, 1) }
        dot(0, 1) // Back-to-back dots with an asymmetric low-bit cursor.
      }
      for (_ <- 0 until 160) rng.nextInt(8) match {
        case 0 => val (x, y) = types(rng.nextInt(types.size)); cfg(x, y)
        case i if i < 4 => load(rng.nextInt(regs), rng.nextInt(beats))
        case _ => dot(rng.nextInt(regs), rng.nextInt(regs))
      }
      cfg(8, 8)

      val words = Array.fill(regs)(BigInt(0))
      val missing = Array.fill(regs)(BigInt(0))
      val expected = mutable.Queue.empty[Reply]
      val requests = mutable.Map.empty[Long, (Cmd, Int)]
      val inflight = mutable.Map.empty[Int, Beat]
      var qa = 8; var qb = 8; var cursor = 0
      var issued, replied, cycles, gets, responses, dots = 0
      var stalls, reordered, independent, chained, parallel, parallelGets, blockedWaw = 0
      var sending = Option.empty[Int]
      var stalledA = Option.empty[(Long, Int)]
      def lane(v: BigInt, pos: Int, width: Int): Int = {
        val m = 1 << width
        val u = (v >> pos).toInt & (m - 1)
        if (width == 1) 1 - 2 * u else if (u < m / 2) u else u - m
      }
      def accept(c: Cmd): Unit = {
        if (mode == "async" || c.op == Config) assert(missing.forall(_ == 0), s"did not drain: $c")
        val sliceStart = cursor
        val result = c.op match {
          case Config => qa = c.a; qb = c.b; cursor = 0; 0
          case Load =>
            assert(missing(c.b) == 0, s"accepted conflicting write to v${c.b}")
            if (missing.exists(_ != 0)) parallel += 1
            words(c.b) = c.data
            missing(c.b) = (BigInt(1) << beats) - 1
            for (i <- 0 until beats) requests(c.addr + 8 * i) = (c, i)
            0
          case Dot =>
            dots += 1
            val sum = (0 until vlen / qa).map { i =>
              lane(words(c.a), i * qa, qa) * lane(words(c.b), cursor + i * qb, qb)
            }.sum
            cursor = (cursor + vlen / qa * qb) % vlen
            sum
        }
        expected.enqueue(Reply(c, result, sliceStart))
        issued += 1
      }
      def checkSlice(r: Reply): Unit = {
        def valid(reg: Int, offset: Int, bits: Int): Boolean =
          (offset / 64 to (offset + bits - 1) / 64).forall(i => !missing(reg).testBit(i))
        val x = r.c.a; val y = r.c.b; val step = mac / qa * qb
        assert(valid(x, r.slices * mac, mac) && valid(y, r.bOffset + r.slices * step, step),
          s"stale slice ${r.slices} of ${r.c}, $qa x $qb, pending=${missing.toList}")
        if (missing(x) != 0 || missing(y) != 0) chained += 1
        else if (missing.exists(_ != 0)) independent += 1
        r.slices += 1
      }

      // Always present the next instruction, including while an older one stalls.
      // Hold both command and D payloads stable until accepted.
      var quiet = 0
      while (quiet < 12) {
        cycles += 1
        assert(cycles < 100000, s"timeout: issued=$issued replied=$replied pending=${missing.toList}")
        val next = program.lift(issued)
        bus.cmd.valid #= next.isDefined
        next.foreach { c =>
          bus.cmd.function_id #= c.op
          bus.cmd.inputs(0) #= c.addr
          bus.cmd.raw_insn #= 11 | (c.op << 12) | (c.a << 15) | (c.b << 20)
        }
        a.ready #= rng.nextInt(4) != 0
        if (sending.isEmpty && rng.nextInt(5) != 0) {
          val ready = inflight.keys.filter(i => inflight(i).due <= cycles).toList.sorted
          if (ready.nonEmpty) sending = Some(ready(rng.nextInt(ready.size)))
        }
        d.valid #= sending.isDefined
        sending.foreach { src =>
          val b = inflight(src)
          if (p.pendingSize > 1) d.source #= src
          d.data #= (b.c.data >> (64 * b.index)) & ((BigInt(1) << 64) - 1)
        }
        clock.waitSampling()
        val fire = next.isDefined && bus.cmd.ready.toBoolean
        if (fire) accept(next.get)
        else if (expected.isEmpty && next.exists(c => c.op == Load && missing(c.b) != 0)) blockedWaw += 1
        val req = if (a.valid.toBoolean) Some(a.address.toLong -> (if (p.pendingSize > 1) a.source.toInt else 0)) else None
        assert(stalledA.isEmpty || stalledA == req, "GET changed under backpressure")
        stalledA = req.filter(_ => !a.ready.toBoolean)
        if (stalledA.isDefined) stalls += 1
        else req.foreach { case (addr, src) =>
          assert(a.opcode.toEnum == Opcode.A.GET && a.size.toInt == 3 && a.mask.toInt == 255)
          assert(src < p.pendingSize && !inflight.contains(src), s"invalid or reused source $src")
          val (c, i) = requests.remove(addr).getOrElse(sys.error(s"unexpected GET $addr"))
          if (inflight.values.exists(_.c.addr != c.addr)) parallelGets += 1
          val delay = if (c.late == i) 32 else 1 + rng.nextInt(6)
          inflight(src) = Beat(c, i, cycles + delay)
          gets += 1
        }
        // No D-to-compute forwarding: a beat accepted now is eligible next cycle.
        if (dut.compute.sel.toBoolean) {
          assert(expected.headOption.exists(r => r.c.op == Dot && r.slices < slices), "spurious MAC slice")
          checkSlice(expected.front)
        }
        if (sending.isDefined && d.ready.toBoolean) {
          val b = inflight.remove(sending.get).get
          val reg = b.c.b
          assert(missing(reg).testBit(b.index), "duplicate D beat")
          if (missing(reg).lowestSetBit < b.index) reordered += 1
          missing(reg) = missing(reg).clearBit(b.index)
          sending = None
          responses += 1
        }
        if (async && fire && next.get.op == Load)
          assert(bus.rsp.valid.toBoolean && expected.front.c == next.get, "missing same-cycle LOAD ack")
        if (bus.rsp.valid.toBoolean) {
          assert(expected.nonEmpty && bus.rsp.status.toInt == 0, "spurious response or CFU error")
          val r = expected.dequeue()
          if (r.c.op == Load && !async) assert(missing(r.c.b) == 0, "legacy LOAD acknowledged early")
          if (r.c.op == Dot) {
            val got = bus.rsp.outputs(0).toBigInt.toInt
            assert(r.slices == slices && got == r.result,
              s"cmd=$replied ${r.c} $qa x $qb cursor=${r.bOffset}: got $got ref ${r.result} slices=${r.slices}")
          }
          replied += 1
        }
        if (replied == program.size) quiet += 1
      }
      assert(issued == replied && expected.isEmpty && requests.isEmpty && inflight.isEmpty && missing.forall(_ == 0))
      assert(gets == responses && gets == program.count(_.op == Load) * beats && stalls > 0)
      assert((reordered > 0) == (beats > 1) && (blockedWaw > 0) == async)
      assert((parallel > 0) == score && (parallelGets > 0) == score)
      // Mixed precision can require only a prefix of B even for a single MAC slice.
      if (!chain) assert(chained == 0, "disabled chaining still consumed a partial vector")
      if (chain && slices > 1 && beats > 1) assert(chained > 0, "no partial vector consumed before final response")
      if (score) assert(independent > 0, "no independent dot overlapped a load")
      println(s"VPU_CHECK $spec cycles=$cycles cmds=$issued dots=$dots GET=$gets outOfOrder=$reordered " +
        s"aStalls=$stalls wawStalls=$blockedWaw parallel=$parallel parallelGets=$parallelGets " +
        s"independent=$independent chain=$chained")
    }
  }
  require(args.nonEmpty, "provide one or more mode:vlen:maclen:vregs profiles")
  args.foreach(run)
  println(s"VPU_HAZARDS_PASS profiles=${args.length}")
}

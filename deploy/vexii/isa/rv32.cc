// Single-hart Vexii bare-metal ISA runner for Chipyard Spike 1.1.1-dev.
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>
#include <fesvr/elfloader.h>
#include <riscv/mmu.h>
#include <riscv/processor.h>
#include <riscv/simif.h>

namespace {
constexpr reg_t BASE = 0x80000000, SIZE = 64u << 20;
constexpr reg_t ONCHIP = 256u << 10, SPARSE = 0x82000000;
constexpr size_t QUANTUM = 1024;
uint64_t macs = 0;

// .insn r 0x0b, 4, 1, rd, rs1, rs2. Accumulation is a separate RV32 add.
reg_t v4s8(processor_t* core, insn_t insn, reg_t pc) {
    auto& x = core->get_state()->XPR;
    uint32_t a = x[insn.rs1()], b = x[insn.rs2()];
    int32_t sum = 0;
    for (unsigned shift = 0; shift < 32; shift += 8)
        sum += int8_t(a >> shift) * int8_t(b >> shift);
    x.write(insn.rd(), sum);  // Spike discards writes to x0, sign-extends RV32 values.
    ++macs;
    return int32_t(pc + 4);
}

// MiCoSoc VpuCfu. Retire each LOAD atomically in program order: scoreboard
// hazards and beat-level chaining affect RTL timing, not the Q8 ISA result.
struct {
    unsigned regs = 2, beats = 2; // default VLEN=128, fixed 64-bit TileLink
    uint64_t bank[4][8]{};
    bool valid[4]{};
    uint64_t configs = 0, loads = 0, dots = 0;
} vpu;

reg_t cfu(processor_t* core, insn_t insn, reg_t pc) {
    auto& x = core->get_state()->XPR;
    const auto a = insn.rs1(), b = insn.rs2();
    if (!(core->get_csr(0xbc0) & 0x80000000u)) throw trap_illegal_instruction(insn.bits());
    switch ((insn.bits() >> 12) & 7) {
    case 2:  // CONFIG: field numbers are the element widths, not XPR values.
        if (a != 8 || b != 8 || insn.rd()) throw trap_illegal_instruction(insn.bits());
        ++vpu.configs;
        break;
    case 4: {  // LOAD: only rs1 names an XPR; rs2 selects a vector bank.
        if (b >= vpu.regs || insn.rd()) throw trap_illegal_instruction(insn.bits());
        const uint32_t addr = x[a];
        if (addr & 7) throw trap_load_address_misaligned(false, addr, 0, 0);
        for (unsigned i = 0; i < vpu.beats; ++i)
            vpu.bank[b][i] = core->get_mmu()->load<uint64_t>(addr + 8 * i);
        vpu.valid[b] = true;
        ++vpu.loads;
        break;
    }
    case 1: {  // VDOT: signed bytes, returning the entire vector sum.
        if (!vpu.configs || a >= vpu.regs || b >= vpu.regs || !vpu.valid[a] || !vpu.valid[b])
            throw trap_illegal_instruction(insn.bits());
        int32_t sum = 0;
        for (unsigned i = 0; i < vpu.beats; ++i)
            for (unsigned shift = 0; shift < 64; shift += 8)
                sum += int8_t(vpu.bank[a][i] >> shift) * int8_t(vpu.bank[b][i] >> shift);
        x.write(insn.rd(), sum);
        ++vpu.dots;
        break;
    }
    default:
        throw trap_illegal_instruction(insn.bits());
    }
    return int32_t(pc + 4);
}

struct Board final : simif_t, memif_t {
    cfg_t config;
    const bool soc;
    std::vector<char> ram;
    std::map<size_t, processor_t*> harts;
    explicit Board(bool soc) : memif_t(nullptr), soc(soc), ram(soc ? ONCHIP + SIZE : SIZE) {
        config.isa = "rv32imafc_zicsr_zifencei_zicntr";
        config.priv = "m";
        if (soc) config.mem_layout = {mem_cfg_t(BASE, ONCHIP), mem_cfg_t(SPARSE, SIZE)};
        else config.mem_layout = {mem_cfg_t(BASE, SIZE)};
        config.hartids = {0};
        debug_mmu = nullptr;
    }
    const cfg_t& get_cfg() const override { return config; }
    const std::map<size_t, processor_t*>& get_harts() const override { return harts; }
    void proc_reset(unsigned) override {}
    const char* get_symbol(uint64_t) override { return nullptr; }
    char* span(reg_t addr, size_t n) {
        const reg_t first = soc ? ONCHIP : SIZE;
        if (addr - BASE < first && n <= first - (addr - BASE)) return ram.data() + (addr - BASE);
        if (soc && addr - SPARSE < SIZE && n <= SIZE - (addr - SPARSE))
            return ram.data() + ONCHIP + (addr - SPARSE);
        return nullptr;
    }
    char* addr_to_mem(reg_t addr) override { return span(addr, 1); }
    // Spike's FESVR ELF loader writes PT_LOAD segments and zero-fills BSS here.
    endianness_t get_target_endianness() const override { return endianness_little; }
    void write(addr_t addr, size_t n, const void* data) override {
        char* dest = span(addr, n);
        if (!dest) throw std::runtime_error("ELF PT_LOAD outside selected RAM layout");
        std::memcpy(dest, data, n);
    }
    bool mmio_fetch(reg_t, size_t, uint8_t*) override { return false; }
    bool mmio_load(reg_t addr, size_t n, uint8_t* out) override {
        if (soc && addr == 0x10001004 && n == 4) {  // UART TX space, no RX
            std::memset(out, 0, n);
            out[2] = 1;
            return true;
        }
        // This is a simulated instruction clock, not a Vexii latency estimate.
        if (n != 4 || (addr != 0x1001bff8 && addr != 0x1001bffc)) return false;
        const uint64_t ticks = harts.at(0)->get_state()->mcycle->read();
        const uint32_t word = addr == 0x1001bff8 ? ticks : ticks >> 32;
        for (unsigned i = 0; i < 4; ++i) out[i] = word >> (8 * i);
        return true;
    }
    bool mmio_store(reg_t addr, size_t n, const uint8_t* data) override {
        if (soc ? (addr == 0x10001000 && n == 4) : (addr == 0x10000000 && (n == 1 || n == 4))) {
            if (std::putchar(data[0]) == EOF) return false;
        } else if (!soc && addr == 0x10000008 && n == 4) {
            uint32_t word = 0;
            for (unsigned i = 0; i < 4; ++i) word |= uint32_t(data[i]) << (8 * i);
            if (std::printf("%08" PRIx32, word) < 0) return false;
        } else return false;
        return std::fflush(stdout) == 0;
    }
};

uint64_t limit() {
    uint64_t n = 100000000000ULL;
    if (const char* s = std::getenv("MAX_INSNS")) {
        const auto end = s + std::strlen(s);
        auto result = std::from_chars(s, end, n);
        if (result.ec != std::errc{} || result.ptr != end || !n)
            throw std::invalid_argument("MAX_INSNS must be a positive decimal integer");
    }
    return n;
}

int run(const char* elf) {
    const auto max = limit();
    const auto vlen = std::getenv("CFU_VLEN");
    if (vlen) {
        if (!std::strcmp(vlen, "128")) vpu.beats = 2;
        else if (!std::strcmp(vlen, "256")) vpu.beats = 4;
        else if (!std::strcmp(vlen, "512")) vpu.beats = 8;
        else throw std::invalid_argument("CFU_VLEN must be 128, 256 or 512");
    }
    if (const auto regs = std::getenv("CFU_VREGS")) {
        if (!vlen) throw std::invalid_argument("CFU_VREGS requires CFU_VLEN");
        if (!std::strcmp(regs, "4")) vpu.regs = 4;
        else if (std::strcmp(regs, "2")) throw std::invalid_argument("CFU_VREGS must be 2 or 4");
    }
    Elf32_Ehdr eh{};
    if (!std::ifstream(elf, std::ios::binary).read(reinterpret_cast<char*>(&eh), sizeof eh)
        || !IS_ELF32(eh) || !IS_ELFLE(eh) || !IS_ELF_RISCV(eh) || !IS_ELF_EXEC(eh)
        || !IS_ELF_VCURRENT(eh) || !eh.e_phnum || !eh.e_shnum)
        throw std::runtime_error("expected a little-endian RV32 executable");
    Board board(vlen != nullptr);
    reg_t entry;
    auto syms = load_elf(elf, &board, &entry, 0, 32);
    if (board.soc && syms.count("__mico_cfu_vlen") && syms.at("__mico_cfu_vlen") != 64 * vpu.beats)
        throw std::runtime_error(std::string("ELF __mico_cfu_vlen does not match CFU_VLEN=") + vlen);
    if (board.soc && syms.count("__mico_cfu_vregs")) {
        const auto need = syms.at("__mico_cfu_vregs");
        if ((need != 2 && need != 4) || need > vpu.regs)
            throw std::runtime_error("invalid or insufficient CFU_VREGS for ELF __mico_cfu_vregs");
    }
    if (!board.addr_to_mem(entry) || !syms.count("pass") || !syms.count("fail")
        || !board.addr_to_mem(syms.at("pass")) || !board.addr_to_mem(syms.at("fail"))
        || syms.at("pass") == syms.at("fail"))
        throw std::runtime_error("need unstripped Vexii ELF with entry in RAM and pass/fail symbols");
    const uint32_t pass = syms.at("pass"), fail = syms.at("fail");
    processor_t cpu(board.config.isa, board.config.priv, &board.config,
                    &board, 0, false, stderr, std::cerr);
    board.harts.emplace(0, &cpu);
    auto& s = *cpu.get_state();
    if (board.soc) {
        s.add_csr(0xbc0, std::make_shared<masked_csr_t>(&cpu, 0xbc0, 0x80000000u, 0));
        cpu.register_custom_insn({0x0b, 0xfe00007f, cfu, cfu, cfu, cfu, cfu, cfu, cfu, cfu});
    } else {
        cpu.register_custom_insn({0x0200400b, 0xfe00707f,
                                  v4s8, v4s8, v4s8, v4s8, v4s8, v4s8, v4s8, v4s8});
    }
    s.pc = int32_t(entry);
    std::fprintf(stderr, "[isa] %s; rv32 entry=%08x pass=%08x fail=%08x\n",
                 elf, uint32_t(entry), pass, fail);
    const auto begin = std::chrono::steady_clock::now();
    int status = 0;
    uint64_t budget = max;
    while (true) {
        const size_t batch = std::min<uint64_t>(QUANTUM, budget);
        cpu.step(batch);
        budget -= batch;
        const uint32_t pc = s.pc;
        // step() stops immediately on a trap. This runtime has no trap handler.
        if (pc == (uint32_t(s.mtvec->read()) & ~3u) || s.mepc->read()) {
            std::fprintf(stderr, "[isa] TRAP mcause=%08x mepc=%08x mtval=%08x pc=%08x\n",
                         uint32_t(s.mcause->read()), uint32_t(s.mepc->read()),
                         uint32_t(s.mtval->read()), pc);
            status = 2;
            break;
        }
        // start.S also reaches pass/mainDone when main returns a nonzero error.
        if (pc == pass || pc == fail) {
            const int32_t rc = s.XPR[10];
            status = pc == fail || rc != 0;
            std::fprintf(stderr, "[isa] %s pc=%08x (%s) a0=%" PRId32 "\n",
                         status ? "FAIL" : "PASS", pc, pc == pass ? "pass" : "fail", rc);
            break;
        }
        if (cpu.halted() || cpu.is_waiting_for_interrupt() || !budget) {
            std::fprintf(stderr, "[isa] %s pc=%08x\n", budget ? "HALTED" : "LIMIT", pc);
            status = budget ? 2 : 124;
            break;
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const uint64_t retired = s.minstret->read();
    if (board.soc)
        std::fprintf(stderr, "[isa] CFU_VLEN=%u cfu_config=%" PRIu64 " cfu_load=%" PRIu64
                     " cfu_vdot=%" PRIu64 " CFU_VREGS=%u\n", 64 * vpu.beats, vpu.configs,
                     vpu.loads, vpu.dots, vpu.regs);
    std::fprintf(stderr, "[isa] instret=%" PRIu64 " v4s8=%" PRIu64 " seconds=%.6f MIPS=%.2f\n",
                 retired, macs, seconds, retired / seconds / 1e6);
    return status;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("usage: run.sh /absolute/path/to/program.elf");
    return run(argv[1]);
} catch (const std::exception& e) {
    std::fprintf(stderr, "[isa] error: %s\n", e.what());
    return 2;
}

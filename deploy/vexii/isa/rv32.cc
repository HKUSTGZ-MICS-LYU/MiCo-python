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
#include <riscv/processor.h>
#include <riscv/simif.h>

namespace {
constexpr reg_t BASE = 0x80000000, SIZE = 64u << 20;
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

struct Board final : simif_t, memif_t {
    cfg_t config;
    std::vector<char> ram;
    std::map<size_t, processor_t*> harts;
    Board() : memif_t(nullptr), ram(SIZE) {
        config.isa = "rv32imafc_zicsr_zifencei_zicntr";
        config.priv = "m";
        config.mem_layout = {mem_cfg_t(BASE, SIZE)};
        config.hartids = {0};
        debug_mmu = nullptr;
    }
    const cfg_t& get_cfg() const override { return config; }
    const std::map<size_t, processor_t*>& get_harts() const override { return harts; }
    void proc_reset(unsigned) override {}
    const char* get_symbol(uint64_t) override { return nullptr; }
    char* addr_to_mem(reg_t addr) override {
        return addr - BASE < SIZE ? ram.data() + (addr - BASE) : nullptr;
    }
    // Spike's FESVR ELF loader writes PT_LOAD segments and zero-fills BSS here.
    endianness_t get_target_endianness() const override { return endianness_little; }
    void write(addr_t addr, size_t n, const void* data) override {
        if (!addr_to_mem(addr) || n > SIZE - (addr - BASE))
            throw std::runtime_error("ELF PT_LOAD outside 0x80000000..0x83ffffff");
        std::memcpy(addr_to_mem(addr), data, n);
    }
    bool mmio_fetch(reg_t, size_t, uint8_t*) override { return false; }
    bool mmio_load(reg_t addr, size_t n, uint8_t* out) override {
        // This is a simulated instruction clock, not a Vexii latency estimate.
        if (n != 4 || (addr != 0x1001bff8 && addr != 0x1001bffc)) return false;
        const uint64_t ticks = harts.at(0)->get_state()->mcycle->read();
        const uint32_t word = addr == 0x1001bff8 ? ticks : ticks >> 32;
        for (unsigned i = 0; i < 4; ++i) out[i] = word >> (8 * i);
        return true;
    }
    bool mmio_store(reg_t addr, size_t n, const uint8_t* data) override {
        if (addr == 0x10000000 && (n == 1 || n == 4)) {
            if (std::putchar(data[0]) == EOF) return false;
        } else if (addr == 0x10000008 && n == 4) {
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
    Elf32_Ehdr eh{};
    if (!std::ifstream(elf, std::ios::binary).read(reinterpret_cast<char*>(&eh), sizeof eh)
        || !IS_ELF32(eh) || !IS_ELFLE(eh) || !IS_ELF_RISCV(eh) || !IS_ELF_EXEC(eh)
        || !IS_ELF_VCURRENT(eh) || !eh.e_phnum || !eh.e_shnum)
        throw std::runtime_error("expected a little-endian RV32 executable");
    Board board;
    reg_t entry;
    auto syms = load_elf(elf, &board, &entry, 0, 32);
    if (!board.addr_to_mem(entry) || !syms.count("pass") || !syms.count("fail")
        || !board.addr_to_mem(syms.at("pass")) || !board.addr_to_mem(syms.at("fail"))
        || syms.at("pass") == syms.at("fail"))
        throw std::runtime_error("need unstripped Vexii ELF with entry in RAM and pass/fail symbols");
    const uint32_t pass = syms.at("pass"), fail = syms.at("fail");
    processor_t cpu(board.config.isa, board.config.priv, &board.config,
                    &board, 0, false, stderr, std::cerr);
    board.harts.emplace(0, &cpu);
    cpu.register_custom_insn({0x0200400b, 0xfe00707f,
                              v4s8, v4s8, v4s8, v4s8, v4s8, v4s8, v4s8, v4s8});
    auto& s = *cpu.get_state();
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

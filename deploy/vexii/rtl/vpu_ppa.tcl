# VpuCfu-only out-of-context runs. Invoke through vpu_ppa.py in a fresh cwd.
# The I/O budget assumes a synchronous neighbour on the same clock; real CPU,
# TileLink and clock-tree delays require integrated implementation separately.
lassign $argv rtl part clk period threads stage
set_param general.maxThreads $threads
read_verilog $rtl
set xdc [open vpu.xdc w]
puts $xdc [format {create_clock -name vpu -period %s [get_ports %s]} $period $clk]
puts $xdc [format {set_input_delay -clock vpu 0 [get_ports -filter {DIRECTION == IN && NAME != %s}]} $clk]
puts $xdc {set_output_delay -clock vpu 0 [all_outputs]}
close $xdc
read_xdc vpu.xdc
synth_design -mode out_of_context -top VpuCfu -part $part
if {[llength [get_clocks]] != 1 || [llength [get_clocks vpu]] != 1} {
    error "Expected one clock on $clk"
}
if {[llength [get_ports {io_dBus_d_payload_data[*]}]] != 64} {
    error "Expected a 64-bit TileLink data bus"
}
if {$stage eq "route"} {
    opt_design
    place_design
    phys_opt_design
    route_design
    report_route_status -file route.rpt
    if {![report_route_status -boolean_check ROUTED_FULLY] || [report_route_status -boolean_check ERRORS_IN_ROUTES]} {
        error "VpuCfu routing incomplete"
    }
}
report_utilization -file utilization.rpt
check_timing -verbose -file coverage.rpt
report_timing_summary -delay_type min_max -report_unconstrained -file timing.rpt
report_timing -delay_type max -max_paths 5 -file setup.rpt
report_timing -delay_type min -max_paths 5 -file hold.rpt
set regs [all_registers -clock vpu]
set n [llength $regs]
if {!$n || $n != [llength [all_registers]]} { error "Unclocked registers or empty module" }
set path [get_timing_paths -delay_type max -max_paths 1]
set internal [get_timing_paths -from $regs -to $regs -delay_type max -max_paths 1]
set hold [get_timing_paths -delay_type min -max_paths 1]
foreach p [list $path $internal $hold] {
    if {[llength $p] != 1} { error "Missing timed path" }
}
report_timing -delay_type max -from $regs -to $regs -max_paths 5 -file internal.rpt
set out [open timing.tsv w]
puts $out "vivado\t[version -short]"
puts $out "clocked_cells\t$n"
puts $out "period_ns\t[get_property PERIOD [get_clocks vpu]]"
puts $out "setup_ns\t[get_property SLACK $path]"
puts $out "reg_to_reg_setup_ns\t[get_property SLACK $internal]"
puts $out "hold_ns\t[get_property SLACK $hold]"
puts $out "startpoint\t[get_property STARTPOINT_PIN $path]"
puts $out "endpoint\t[get_property ENDPOINT_PIN $path]"
close $out
puts "VPU_OOC_DONE stage=$stage"

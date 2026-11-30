/* The network's weights, embedded in the DLL (tools/export_weights.py writes the file). */
    .section .rdata,"dr"
    .balign 16
    .globl plaz_weights_start
    .globl plaz_weights_end
plaz_weights_start:
    .incbin "weights/runB-c200.bin"
plaz_weights_end:

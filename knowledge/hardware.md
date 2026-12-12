# Hardware notes

## Memory (ECC) errors
Signs: "ECC", "ddr error", "memory error", "machine check". Corrected errors are a warning: the
hardware repaired the data. Uncorrected errors are critical, because data may be wrong.
Next steps: count the errors per node, move jobs away from that node, run a memory test, and
replace the module if the errors return.

## CPU cache and TLB errors
Signs: "data TLB error", "cache parity error", "data storage interrupt". One job failing on many
nodes often points to a software bug, such as a bad memory address. One node failing with many
jobs points to hardware.
Next steps: compare nodes and jobs, then run diagnostics on the node that repeats.

## Disk problems
Signs: "I/O error", "bad sector", "read-only file system", "no space left on device". A full disk
is easy to fix; I/O errors can mean the disk is failing.
Next steps: check free space and SMART health values, make sure a backup exists, and replace a
failing disk.

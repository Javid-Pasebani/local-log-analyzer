# Software notes

## Failed logins and denied access
Signs: "permission denied", "access denied", "authentication failure", "invalid user". A few
failures are often typing mistakes. Many failures from one address can be a password attack.
Next steps: group the failures by user and address, block suspicious addresses, and check whether a
login succeeded after the failures.

## Service crashes and restarts
Signs: "segmentation fault", "core dumped", "service terminated unexpectedly", "exited with code".
Next steps: read the lines just before the crash, check recent updates and configuration changes,
and look for a restart loop.

## Out of memory
Signs: "out of memory", "oom-killer", "cannot allocate memory", "OutOfMemoryError". The system or a
program used all available memory, and processes may have been stopped.
Next steps: find the process that grew, check for a memory leak, then set a limit or add memory.

# Network notes

## Network link failures
Signs: "link failed", "link down", "packet loss", "receiver error". Short single events can be
normal during maintenance. Repeated events on one port point to a cable, port or switch.
Next steps: check the port counters, change the cable or port, and look for other nodes on the
same switch.

## Timeouts and refused connections
Signs: "connection timed out", "connection refused", "connection reset". Refused usually means the
machine answers but nothing listens on that port. A timeout means no answer: an overloaded server,
a firewall or a routing problem.
Next steps: check that the service runs, test the port from the client, then check firewall rules
and server load.

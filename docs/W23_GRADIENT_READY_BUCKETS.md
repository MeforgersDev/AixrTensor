# W23 asynchronous gradient-ready CPU buckets

A checked canonical bucket plan bounds total elements, slots, tied
contributors, individual bucket sizes and submission queue depth.
An independent background worker owns the native CPU TCP rank. The
caller supplies individual gradient contributions or explicit unused
contributions. All contributions for a tied parameter sum in stable
local slot storage; duplicate producer IDs are rejected. Locally
out-of-order readiness is buffered, but collective bucket start order
remains canonical and plan metadata must agree between ranks.

No-sync microbatches accumulate complete local gradient sums without
starting any network collective. Synchronized backward supplies its
sample count in advance; the worker computes the global sample count,
then reduces ready buckets while the caller can continue backward.
Actual completion is observable through a condvar diagnostic, not
through prematurely published gradients. Early reduced buckets remain
private until all buckets finish and a global finite vote succeeds.
Late nonfinite contributions produce a shared skip; empty batches
return a distinct result. Incomplete or cancelled backward closes the
queue, cancels native rank group and joins the worker (pending
collectives use the configured transport timeout).

Targeted tests use actual independent OS rank children in worlds 2,
3 and 4. Each completes one bucket before the caller submits either
late gradient; then submits the last bucket before the middle bucket
to prove canonical launch order. Test both tied producer orderings,
no-sync accumulation, unused producer, duplicate rejection,
independent weighted scalar gradient comparison, late NaN that causes
all ranks to discard earlier reductions, and empty batch. Separate
two-rank case cancels after the early bucket. Native run totals 27
collective generations in each world; respective scalar payload is
1,056 / 1,584 / 2,112 bytes in each direction. Three targeted tests
passed; 11 real rank processes (including cancellation).

TRX04 bounded CPU overlap primitive. No automatic autograd hook
integration, bucket rebucketing, GPU or RDMA claim; global gradient
norm clipping and optimizer mutation remain separate existing APIs.
The test establishes actual earlier network reduction completion
during the backward lifetime, not a physical throughput/speedup claim.

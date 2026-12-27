# Would example lookup still win with the same memory?

This is an exploratory follow-up. We already know how the full example bank scored on MASSIVE. We freeze these choices before calculating their scores. We reuse the two test sets and make no claim of a fresh replication.

## A shared source of information

Repeat the [independent frozen collector](../replication/collector-protocol.md) on both CLINC150 and MASSIVE. Preserve all menus, seeds, feature vectors, row order, test partitions, frozen answers and guards. On each of 384 training requests the frozen classifier supplies its answer. If it is active and confirmed, give the same vector and issued class to every method, at the original block boundaries. Neither method chooses its history. Never consult test labels to populate or choose a memory. Do not update during scoring.

## Spend the same 57,408 bytes

Use the same 20 frozen prototypes per menu. Four labels remain protected. Every method keeps one uint32 count for each of 16 active classes. Allocate per class, so no label ID is needed. Count persistent adaptive array bytes only, excluding the frozen reader, transient arithmetic, input data and software overhead. All method state starts empty on each of 40 runs.

* **Head.** Keep the original float32 sum of confirmed features per label. Score using the unit direction halfway between the original prototype and the normalized sum. This averages the two directions before normalization. Use the original prototype for an empty slot.
* **Latest.** Keep the most recent confirmed float32 vector per label. For this and each retrieval rule, let every label compete using the higher of its original score or any retained example score.
* **Four packed.** Keep the four latest confirmed vectors per label in an int8 ring. Round each component times 127 divided by the largest absolute component, using nearest-even rounding. Normalize back to unit length for cosine scoring. A positive scale cancels upon normalization. The four slots require the same space as a single float32 vector. Use the same counting rule and the same space even when a class receives few examples.
* **Four exact.** The same ring at full precision isolates the effect of quantization. It exceeds the main budget.
* **All.** Keep all accepted float32 examples with 32-bit class IDs, as in the original collector. This is a reference with variable memory, outside the main budget.

Use class ID order for ties. All scores remain guarded. Always return the frozen prediction when it chose a protected label.

## Report both datasets independently

The primary contrast is four packed examples against the head at the same memory. Report the signed difference in percentage points by represented active intent on each corpus and each menu. Report per-request and protected accuracy, and how often quantizing four examples changed the chosen label. Count corrected and newly incorrect active decisions against the head. Report all results, even a reversal. A common recommendation requires a lead of two points on both corpora and positive differences on every menu in the same direction. Compare equal state only. These measurements say nothing about the time or energy each method needs.

Check that the original MASSIVE collector's frozen, confirmed and open predictions match in every row. On CLINC check the frozen predictions against the original 384-request checkpoint. Compare protected answers and exact byte counts as invariants.

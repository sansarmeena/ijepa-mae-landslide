# Threshold check: method, written before any curve was computed (17 December 2026)

Diagnosis only. It cannot change the frozen outcome (outcome 3, unclear), and it uses two test sets that were already scored.

**Question.** Outside Emilia-Romagna the public models mark too little. Is that only because the cut-off is wrong?

**What is computed.** The same 15 decoders (3 encoders, seeds 0-4), no training. For every pixel: the landslide score minus the background score. The scores so far used a cut-off of 0 on this difference (same as probability 0.5).
1. IoU at cut-off 0. It must reproduce the saved pixel counts exactly, or nothing is read.
2. IoU at the cut-off that gives the best pooled IoU on the Emilia-Romagna validation patches, chosen per decoder. This is the only cut-off we could use in practice without labels from the new events.
3. IoU at the best cut-off for the test set itself. This uses the test labels, so it is an upper limit and never a score to report as performance.
4. Average precision (AP) over all cut-offs, pooled pixels. A random score gives the landslide share of the pixels.

Sets: GDCLD validation (17,729 patches); Landslide70K without `ydl_32` (2,025), also split into CAS and LMHLD.

**How it will be read,** per encoder and set, mean over five seeds:
- **A. Only the cut-off:** the Emilia-Romagna cut-off (2) raises IoU by at least 0.05 over (1).
- **B. Cut-off wrong, but not fixable from Emilia-Romagna:** (2) gains less than 0.05, (3) gains at least 0.05. (3) always gains something, because it is tuned on the test labels.
- **C. Not the cut-off:** (3) gains less than 0.05.

AP differences between encoders are called notable from 0.05, with a 97.5 % Welch interval over seeds shown beside them.

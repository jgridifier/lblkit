## interval: Refresher: a 95% interval

We run each check several times with different random seeds and resample the cases (a *bootstrap*). The 95% interval is the range the score lands in for 95 of 100 resamples. A narrow bar means the number is stable; a wide one means few cases or a lot of luck. When two methods' bars overlap a lot, do not read much into which dot is higher.

## auc: Refresher: AUC

Pick one wrong link and one right link at random. AUC is the chance the method gives the wrong one the higher "this looks wrong" score. 0.5 is a coin flip. 1.0 is perfect. Below 0.5 means the method is fooled: it trusts wrong links more than right ones.

## chance: Refresher: why we show chance

A score means nothing without a baseline. Hit@3 of 0.40 sounds poor, but if there are 60 possible targets, a random guess gets about 0.05, so 0.40 is eight times better. Each chart puts a grey tick where a random guess would land.

## fdp: Refresher: false discovery proportion

Of all the clauses a method flags as gaps, what share were not gaps? An FDP of 0.10 means one flag in ten is a false alarm. The gap finder sets a target (10% by default) and we check whether it keeps to it.

## balanced: Refresher: balanced accuracy

Most link pairs do not conflict, so a method that always says "no conflict" would look 90% accurate. Balanced accuracy averages the hit rate on real conflicts and on non-conflicts, so that trick scores 0.5.

## ece: Refresher: calibration error (ECE)

If a method says "70% likely wrong" for a hundred links, about seventy should be wrong. Expected calibration error is the average gap between what it says and what happens, over all the scores it gives. 0 is perfect; 0.10 is our gate.

## pvalue: Refresher: p-value

How surprising is this clause's best match, if it really had a partner? A small p-value means "real matches almost never look this poor". It is not the chance the clause is a gap; it is how unusual it looks next to clauses we know are covered.

## isotonic: Refresher: isotonic fit

A curve that can only go up (or stay flat). It turns raw scores into probabilities without assuming a shape like a straight line or an S-curve: only that a higher raw score never means a lower chance of being wrong.

## dawid-skene: Refresher: Dawid–Skene

Several judges label the same items and you never see the truth. Dawid–Skene guesses each item's answer, then asks how often each judge agrees with those guesses on right items and on wrong items, then re-guesses the answers weighting judges by how reliable they look, and repeats until nothing moves. It is the standard way to combine labellers, and it assumes that, once you know an item's true answer, one judge's vote tells you nothing about another's.

## fisher: Refresher: Fisher's exact test

Two judges each accepted some decoys. If they slipped independently, how often would they overlap on this many decoys or more? Fisher's test answers that exactly, by counting every way the same number of acceptances could fall across the decoys. A tiny answer means the overlap is not luck.

"""Laboratory turnaround delays, out-of-order arrivals, lost results and non-random
missingness.

Event-based re-implementation of the deployment feedback loop, built on top of the
study code (src/): base models, masks, OOF residuals and the corrector fit are the
study's functions; only the *timing* of the returned laboratory results changes.
At the settings of the paper (Dow D = 1/2/3 assay intervals, FCC D = 0) the engine
reproduces the study's corrected predictions exactly on every scored step.
"""

"""Timing conditions of the sweep (ids are stable: they seed the random streams)."""


def dow_conditions():
    c = []
    for D in (1, 2, 3):                                   # protocol of the paper      
        c.append(dict(id=100 + D, name=f"interval_D{D}", kind="count", count=D))
    for i, h in enumerate((0, 1, 2, 4, 8, 12, 24)):       # clock-time turnaround
        c.append(dict(id=200 + i, name=f"fixed_{h}h", kind="fixed", hours=float(h)))
    k = 0
    for m in (2, 4, 8):                                   # random turnaround (log-normal)
        for sg in (0.5, 1.0):
            c.append(dict(id=300 + k, name=f"lognorm_med{m}h_s{sg}", kind="lognormal",
                          median_h=float(m), sigma=sg))
            k += 1
    for i, q in enumerate((0.1, 0.3, 0.5)):               # lost results, otherwise D=1
        c.append(dict(id=400 + i, name=f"loss{int(q*100)}_fixed_0h", kind="fixed",
                      hours=0.0, loss=q))
    c.append(dict(id=410, name="loss30_lognorm_med4h_s0.5", kind="lognormal",
                  median_h=4.0, sigma=0.5, loss=0.3))
    return c


def fcc_conditions():
    c = []
    for i, h in enumerate((0, 1, 2, 4, 8, 12, 24)):
        c.append(dict(id=200 + i, name=f"fixed_{h}h", kind="fixed", hours=float(h)))
    k = 0
    for m in (1, 2, 4):
        for sg in (0.5, 1.0):
            c.append(dict(id=300 + k, name=f"lognorm_med{m}h_s{sg}", kind="lognormal",
                          median_h=float(m), sigma=sg))
            k += 1
    for i, q in enumerate((0.1, 0.3, 0.5)):               # lost results on top of the mask
        c.append(dict(id=400 + i, name=f"loss{int(q*100)}_fixed_0h", kind="fixed",
                      hours=0.0, loss=q))
    c.append(dict(id=410, name="loss30_lognorm_med2h_s0.5", kind="lognormal",
                  median_h=2.0, sigma=0.5, loss=0.3))
    return c

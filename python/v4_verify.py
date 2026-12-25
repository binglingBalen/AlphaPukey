"""Order 01+02 (THEORY17+18 sealed). No training and no accelerator use."""
from fractions import Fraction
import os
from v4_cpu import ROOT, CpuNet, states
from v4_model import PolicyValueNet, TEACHER_512, STUDENT_256, remaining, V4_COLUMNS
from v4_curriculum import (
    anti_forgetting_bounds,
    calibrate,
    calibrate_hybrid,
    compute_hazard_weights,
    damped_hazard_weights,
    late_band_retention_ok,
    power_law_budget_check,
    promotion,
)
from v4_eprocess import FamilyLedger, PrefixCounts, TestSpec, bound, bridge18, decide, ingest, register
import torch
import numpy as np


def test_t17_t18_theory_contracts():
    # 1. THEORY18-R1 exact 7-row anti-forgetting bounds + power-law budget admission
    assert anti_forgetting_bounds(["0.995", "0.995", "0.010", "0.0077"], ["0.012"] * 4, "0.95")["l_rel"] == 0
    assert anti_forgetting_bounds(["0.8"], ["0.2"])["l_rel"] == 0
    assert anti_forgetting_bounds(["0.995", "0.995"], ["0.012", "0.012"])["l_rel"] == 0
    assert anti_forgetting_bounds(["0.1", "0.2"], ["0", "0"])["l_abs"] == Fraction(18, 25)
    assert anti_forgetting_bounds(["1"], ["0"])["status"] == "REJECT_ZERO_REF"
    r6 = anti_forgetting_bounds(["0.1", "0.2"], ["0.05", "0.04"])
    assert r6["l_abs"] == Fraction(323, 500) and r6["l_rel"] == Fraction(323, 360)
    r7 = power_law_budget_check(["0.07", "0.07"], ["0.1", "0.1"], ["1", "1"], ["1", "1"],
                                ["0.1", "0.1"], ["0", "0"], ["0", "0"], ["1", "1"], budget="1")
    assert not r7["feasible"] and r7["total_min"] == Fraction(6, 5)
    assert not power_law_budget_check(["0.07"], ["0.1"], ["0"], ["1"], ["0.1"], ["0"], ["0"], ["1"])["feasible"]

    # 2. THEORY18-T3 damped curriculum preserves late floors & dampens 2-cycle oscillation
    died = [240, 23, 3, 0, 1, 2]
    entered = [2000, 1760, 1737, 1734, 1734, 1733]
    bands = [dict(died=d, entered=n) for d, n in zip(died, entered)]
    qs = damped_hazard_weights(bands, prev_weights=[1/6]*6, late_floor=0.08, damping=0.5)
    assert abs(float(qs.sum()) - 1.0) < 1e-6 and all(qs[i] >= 0.08 - 1e-6 for i in range(2, 6))

    # 3. THEORY17-T2 + R1 hybrid calibration handles degenerate zero-disagreement heads gracefully
    rows = np.zeros((16, 4))
    rows[:, 0] = 10.0; rows[:, 1] = 12.0; rows[:, 2] = 12.0; rows[:, 3] = 0.0
    c_hyb, b0_hyb, n_hyb, ucb_hyb = calibrate_hybrid(rows, prev_c=1.0, prev_b0=0.0)
    assert n_hyb == 16 and c_hyb == 1.0 and b0_hyb > 0.0 and ucb_hyb is not None

    # 4. THEORY17-T3 + R1 exact 5-API FWER e-process + bridge18
    led = FamilyLedger()
    s2 = register(led, "fam2", "t1", "v4", "stock", "clear", weight_num=1, weight_den=2)
    assert isinstance(s2, TestSpec) and s2.threshold == Fraction(40)
    assert register(led, "fam2", "t1_dup", "v4", "stock", "clear", weight_num=1, weight_den=2) == "REJECT"
    assert decide(s2, PrefixCounts(n=8, plus=8), led) == "HOLD"
    assert decide(s2, PrefixCounts(n=12, plus=10, unresolved=2), led) == "HOLD"
    for i in range(10):
        res = ingest(led, s2, i, f"r{i}", 1, 0)
        assert res != "CONFLICT"
    assert ingest(led, s2, 0, "r0", 0, 1) == "CONFLICT"
    c10, _, _ = ingest(led, s2, 0, "r0", 1, 0)
    assert decide(s2, c10, led) == "PASS_DIRECTION"
    s4 = register(led, "fam4", "t4", "a4", "a3", "clear", weight_num=1, weight_den=4)
    assert decide(s4, PrefixCounts(n=10, plus=10), led) == "HOLD"
    assert decide(s4, PrefixCounts(n=11, plus=11), led) == "PASS_DIRECTION"
    iv = bridge18(s2, dict(delta_18="0.005", s_a="0.965", s_b="0.960", l_a="0", u_a="0.007", l_b="0", u_b="0.007"))
    assert iv == (Fraction(-351, 200000), Fraction(293, 25000))
    assert bridge18(s2, {}) == "EARLY_ONLY"

    # 5. V4.2 Guardrail #4: R15-R99 late-band retention gate
    mk_ev = lambda clr, ent15: dict(clears=clr, bands=[dict(entered=2000), dict(entered=1900), dict(entered=ent15), {}, {}, {}])
    ok1, _, _ = late_band_retention_ok(mk_ev(990, 1000), mk_ev(987, 1000), max_drop=0.005)
    ok2, _, _ = late_band_retention_ok(mk_ev(990, 1000), mk_ev(980, 1000), max_drop=0.005)
    assert ok1 and not ok2
    print("test_t17_t18_theory_contracts PASS (7-row R1, damped q, hybrid b0, 5-API FWER, bridge18, late_guard)")


def test_v4_hazard_curriculum_and_promotion_fsm():
    died = [240,23,3,0,1,2]
    entered = [2000,1760,1737,1734,1734,1733]
    q = compute_hazard_weights([dict(died=d,entered=n) for d,n in zip(died, entered)])
    assert abs(q.sum()-1) < 1e-6 and q[0] > q[1] > q[3] > 0
    def make(c,d):
        return dict(episodes=16, seed=11, mode="policy", per_ep_clear=[c]*16, per_ep_zd=[d]*16)
    lo, hi, nd = make(0,0), make(1,0), make(1,1)
    cliff = dict(rescue_clear=.9)
    cases = [(lo,hi,"PROMOTE"), (hi,hi,"HOLD"), (hi,lo,"ROLLBACK"), (hi,nd,"PROMOTE")]
    for a,b,status in cases:
        assert promotion(a,b,cliff,cliff)[0] == status
    assert promotion(hi,nd,cliff,dict(rescue_clear=.88))[0] == "HOLD"
    print("test_v4_hazard_curriculum_and_promotion_fsm PASS", q.tolist(), "PROMOTE HOLD ROLLBACK")


def test_v4_shop_and_calibration():
    x = torch.zeros(5, 408)
    x[:, 6] = torch.tensor([42, 42, 42, 98, 99]) / 99
    x[1:, 5] = 1
    x[2, 54] = 1
    assert remaining(x).tolist() == [58, 57, 58, 1, 1]

    assert calibrate([], 1.5) == (1.5, 0, None)
    pairs = np.zeros((16, 4))
    pairs[:, 3] = 0.01
    pairs[0] = np.nan
    assert calibrate(pairs, 1.5) == (1.5, 15, None)
    pairs[0] = pairs[1]
    upper, n, ucb = calibrate(pairs, 1.5)
    assert n == 16 and upper == 2.75
    pairs[:, 3] = ucb / 2
    assert calibrate(pairs, 1.5)[0] == 1.75
    pairs[:, 3] = ucb * 10
    assert calibrate(pairs, 1.5)[0] == 0.875
    print("test_v4_shop_and_calibration PASS rem=[58,57,58,1,1] n=15 hold=1.5 n=16 EMA=[2.75,1.75,0.875]")


@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    test_t17_t18_theory_contracts()
    test_v4_hazard_curriculum_and_promotion_fsm()
    test_v4_shop_and_calibration()
    x, mask = states(64)
    print("CPU win-mkl-avx2 64 real states, phase counts", x[:,:6].sum(0).tolist())
    for arch in (TEACHER_512, STUDENT_256):
        net = PolicyValueNet(arch, "v4").eval()
        file = ROOT / ".tmp" / f"parity{arch.hidden_dim}.pukey"
        other = file.with_suffix(".rust")
        net.export_pukey(file)
        with CpuNet(file) as cpu:
            lp, rows = cpu(x, mask)
            assert cpu.lib.v4_save(cpu.handle, os.fsencode(other)) == 0
        assert file.read_bytes() == other.read_bytes()
        restored = PolicyValueNet.load_pukey(other)
        assert all(torch.equal(v,restored.state_dict()[k]) for k,v in net.state_dict().items())
        actor = (net.actor(x, mask)-lp).abs().max().item()
        errs = (net.critic(x)-rows).abs().amax(0).tolist()
        print(arch.hidden_dim, "WT2 byte roundtrip PASS actor", actor, "critic", errs, flush=True)
        assert np.max([actor]+errs)<1e-4
        v,r,c,d,end,sig = rows.T
        rem = remaining(x)
        assert ((0<=d)&(d<=c)&(c<=1)&(rem*c<=v)&(v<=rem-1+c)).all()
    net = PolicyValueNet(STUDENT_256, "stock", True).eval()
    file = ROOT / ".tmp" / "a0.pukey"
    net.export_pukey(file)
    x[:,V4_COLUMNS] = 1
    with CpuNet(file) as cpu:
        lp, rows = cpu(x,mask)
        _,v,r,c,d = net.critic(x)
        ref = torch.stack([v,r.sigmoid(),c.sigmoid(),d.sigmoid()],1)
        assert (net.actor(x,mask)-lp).abs().max()<1e-4 and (ref-rows[:,:4]).abs().max()<1e-4
    print("A0 zero input columns stock parity PASS")


if __name__ == "__main__":
    verify()

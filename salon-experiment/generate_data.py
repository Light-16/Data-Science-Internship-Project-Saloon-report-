"""Generate SYNTHETIC data for a fictional salon & spa chain. No real clients or sales.
The effects planted here are listed in TRUTH so the analysis can be checked against them.
The analysis notebook never imports this file."""
import numpy as np, pandas as pd
from pathlib import Path
rng = np.random.default_rng(2026)
OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)

TRUTH = dict(change_price_F=1.09, change_price_M=0.97, change_extra_churn_M=0.06,
             reminder_noshow_mult_new=0.70, reminder_noshow_mult_returning=0.84, reminder_to_cancel=0.35)

START, END, LAUNCH = pd.Timestamp("2025-10-01"), pd.Timestamp("2026-09-30"), pd.Timestamp("2026-07-01")
NDAYS = (END - START).days + 1

# 22 outlets: 12 in Coimbatore (got the change), 10 in Tiruppur/Erode (did not)
outlets = pd.DataFrame({"outlet_id": [f"OT{i:02d}" for i in range(1, 23)],
                        "region": ["Coimbatore"]*12 + ["Tiruppur-Erode"]*10})
size = rng.uniform(0.7, 1.3, 22); price_lvl = rng.normal(1.0, 0.05, 22) + np.r_[np.full(12, .05), np.zeros(10)]
outlets.to_csv(OUT/"outlets.csv", index=False)
stylists = pd.DataFrame([(f"ST{o+1:02d}{k}", f"OT{o+1:02d}", int(rng.integers(1, 12)))
                         for o in range(22) for k in range(1, 8)], columns=["stylist_id","outlet_id","experience_years"])
stylists.to_csv(OUT/"stylists.csv", index=False)

# canonical service: (price, gender, [name variants used by different outlets])
SERVICES = {
 "Haircut Men": (250,"M",["Haircut - Men","Gents Cut","MENS HAIRCUT","hair cut (m)"]),
 "Beard Trim":  (150,"M",["Beard Trim","Beard Styling","BEARD TRIM ","trim - beard"]),
 "Haircut Women": (500,"F",["Haircut - Women","Ladies Cut","WOMENS HAIRCUT","hair cut (f)"]),
 "Hair Spa":    (900,"U",["Hair Spa","HairSpa","Spa - Hair","HAIR SPA TREATMENT"]),
 "Hair Colour": (1500,"U",["Hair Colour","Hair Color","Colouring - Global","HAIR COLOUR"]),
 "Facial":      (1100,"U",["Facial","Face Treatment","FACIAL - CLASSIC","facial basic"]),
 "Threading":   (80,"F",["Threading","Eyebrow Threading","THREADING","eyebrows"]),
 "Body Massage":(1800,"U",["Body Massage","Full Body Spa","MASSAGE 60 MIN","body spa"]),
}
snames = list(SERVICES)
P = {"M": np.array([.52,.22,0,.07,.07,.07,0,.05]), "F": np.array([0,0,.28,.18,.12,.17,.18,.07])}
style = rng.integers(0, 4, (22, len(snames)))          # which spelling each outlet uses
variant = np.array([[SERVICES[s][2][style[o,j]] for j,s in enumerate(snames)] for o in range(22)], dtype=object)

# seasonality shared by both regions (festive/wedding peaks, Aadi lull)
month_price = {10:1.07,11:1.04,12:1.02,1:1.03,2:1.02,3:1.00,4:1.01,5:1.02,6:0.98,7:0.95,8:1.04,9:1.07}
month_vol   = {10:1.00,11:.95,12:.92,1:.96,2:.93,3:.90,4:.94,5:.98,6:.90,7:.82,8:.97,9:1.00}

NC = 46000
home = rng.choice(22, NC, p=size/size.sum())
gender = rng.choice(["F","M"], NC, p=[.57,.43])
noshow_p = rng.beta(0.45, 3.4, NC)                    # persistent client habit
spend = rng.lognormal(0, 0.22, NC)
mean_gap = rng.gamma(6, 9, NC)                        # days between visits
churn = rng.beta(2, 14, NC)
first = np.where(rng.random(NC) < .45, rng.uniform(0, 50, NC), rng.uniform(0, NDAYS, NC))

rows = []
def make_row(o, g, cid, day, ns_p, sp, walk):
    date = START + pd.Timedelta(days=int(day)); post = date >= LAUNCH; treated = o < 12
    j = rng.choice(len(snames), p=P[g]); base = SERVICES[snames[j]][0]
    price = base*price_lvl[o]*month_price[date.month]*sp*rng.lognormal(0,.12)
    if post and treated: price *= TRUTH[f"change_price_{g}"]
    start = date + pd.Timedelta(hours=int(rng.integers(10, 20)), minutes=int(rng.choice([0,30])))
    status, cancelled_at = "Completed", pd.NaT
    if not walk:
        u = rng.random()
        if u < ns_p:                                  # true no-show, but system says Cancelled
            status = "Cancelled"
            if rng.random() < .5: cancelled_at = start + pd.Timedelta(minutes=int(rng.integers(15, 600)))
        elif u < ns_p + .07:
            status, cancelled_at = "Cancelled", start - pd.Timedelta(hours=float(rng.uniform(2, 72)))
    rows.append((outlets.outlet_id[o], f"ST{o+1:02d}{rng.integers(1,8)}", cid, g, "Walk-in" if walk else "Booked",
                 start, variant[o,j], round(price) if status=="Completed" else 0, status, cancelled_at))

for c in range(NC):
    d, o, g = first[c], home[c], gender[c]
    while d < NDAYS:
        date = START + pd.Timedelta(days=int(d))
        if rng.random() < month_vol[date.month]:
            make_row(o, g, f"CL{c:06d}", d, noshow_p[c], spend[c], False)
        extra = TRUTH["change_extra_churn_M"] if (o < 12 and g == "M" and date >= LAUNCH) else 0
        if rng.random() < churn[c] + extra: break
        d += max(7, rng.gamma(4, mean_gap[c]/4))

n_booked = len(rows)
for _ in range(int(n_booked*0.22)):                   # walk-ins carry no client ID
    date_i = rng.integers(0, NDAYS)
    while rng.random() > month_vol[(START + pd.Timedelta(days=int(date_i))).month]: date_i = rng.integers(0, NDAYS)
    make_row(rng.choice(22, p=size/size.sum()), rng.choice(["F","M"], p=[.5,.5]), None, date_i, 0, rng.lognormal(0,.22), True)

cols = ["outlet_id","stylist_id","client_id","client_gender","booking_type","start_time","service_name","service_amount","status","cancelled_at"]
appt = pd.DataFrame(rows, columns=cols).sort_values("start_time").reset_index(drop=True)
appt.insert(0, "appointment_id", [f"AP{i:07d}" for i in range(len(appt))])

done = appt[appt.status=="Completed"]
buy = done.sample(frac=0.30, random_state=1)
prod = pd.DataFrame({"appointment_id": buy.appointment_id.values, "outlet_id": buy.outlet_id.values,
                     "sale_date": buy.start_time.dt.date.values,
                     "product": rng.choice(["Shampoo","Conditioner","Serum","Face Cream","Beard Oil","Hair Mask"], len(buy)),
                     "amount": np.round(rng.lognormal(np.log(320), .45, len(buy)))})
dups = appt.sample(frac=0.004, random_state=2)         # double-synced rows
pd.concat([appt, dups]).sort_values("appointment_id").to_csv(OUT/"appointments.csv.gz", index=False)
prod.to_csv(OUT/"product_sales.csv.gz", index=False)

# ---------- experiment: 4 weeks, 5 Oct - 1 Nov 2026, client-level 50/50 ----------
seen = appt.client_id.dropna().unique(); idx = np.array([int(x[2:]) for x in seen])
active = rng.choice(idx, 11800, replace=False)
newc = np.arange(NC, NC+2600)
ex = []
for c in np.r_[active, newc]:
    new = c >= NC
    p = rng.beta(0.45, 3.4) if new else noshow_p[c]
    g = rng.choice(["F","M"], p=[.57,.43]) if new else gender[c]
    o = rng.choice(22, p=size/size.sum()) if new else home[c]
    sp = rng.lognormal(0,.22) if new else spend[c]
    arm = "reminder" if rng.random() < .5 else "control"
    mult = TRUTH["reminder_noshow_mult_new" if new else "reminder_noshow_mult_returning"]
    enrol = rng.integers(0, 21)
    for k in range(1 + rng.binomial(2, .18)):
        day = enrol + 12*k
        if day > 27: break
        p_ns, p_c = p, .07
        if arm == "reminder": p_ns = p*mult; p_c = .07 + (p - p_ns)*TRUTH["reminder_to_cancel"]
        u = rng.random(); outcome = "no_show" if u < p_ns else ("cancelled" if u < p_ns+p_c else "completed")
        j = rng.choice(len(snames), p=P[g])
        rev = SERVICES[snames[j]][0]*price_lvl[o]*1.05*sp*rng.lognormal(0,.12) + (rng.lognormal(np.log(320),.45) if rng.random()<.3 else 0)
        ex.append((f"CL{c:06d}", arm, outlets.outlet_id[o], g, "new" if new else "returning",
                   pd.Timestamp("2026-10-05")+pd.Timedelta(days=int(day)), outcome, round(rev) if outcome=="completed" else 0))
exp = pd.DataFrame(ex, columns=["client_id","arm","outlet_id","client_gender","client_type","appointment_date","outcome","revenue"])
exp.to_csv(OUT/"experiment.csv.gz", index=False)
print("appointments", len(appt)+len(dups), "products", len(prod), "total", len(appt)+len(dups)+len(prod))
print("experiment rows", len(exp), "clients", exp.client_id.nunique(), "booked share", n_booked/len(appt))

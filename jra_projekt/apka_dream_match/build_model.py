"""Dream Match apka: model + profily Umamusume koní + zostavenie index.html.

Spúšťa sa z priečinka projektu (kde je jra_features.pkl z notebooku 02 a data_en/ s preloženými CSV):
    python apka_dream_match/build_model.py
Voliteľne:  --features jra_features.pkl  --data data_en  --app apka_dream_match

Výstupy (do priečinka apky): model.json, check.json (kontrolný výpočet pre test JS = Python) a index.html
(page.html + logic.js + model.json v jednom súbore).

Model apky je zámerne jednoduchší než model v notebooku 03: multinomická logistická regresia na kompaktnej sade
premenných, ktorú vieme prepočítať priamo v prehliadači (logic.js), plus vhodnosť na vzdialenosť (Sprint/Mile/
Medium/Long). Profil koňa = jeho celá kariéra v JRA.
"""
# 🎓 ===== NA UČENIE: ako funguje apka a prečo tento skript =====
# 🎓 Apka (index.html) beží v prehliadači bez Pythonu. Prehliadač nevie spustiť scikit-learn,
#    preto: 1) tu v Pythone naučíme jednoduchý model (logistickú regresiu), 2) jeho „vnútro“
#    (koeficienty, priemery a odchýlky na škálovanie, mediány) uložíme do JSON, 3) v
#    JavaScripte (logic.js) zopakujeme ten istý výpočet: škálovanie → lineárne skóre → softmax.
# 🎓 Prečo logistická regresia a nie gradient boosting: LR je len vzorec (vážený súčet + softmax), ktorý
#    sa dá v JS napísať na pár riadkov. 2 000 stromov z HGB by sa prepisovalo a prenášalo oveľa ťažšie.
# 🎓 check.json = kontrola, že JS počíta presne to isté ako Python (rovnaké vstupy → rovnaké pravdepodobnosti).
import argparse  # 🎓 spracovanie prepínačov z príkazového riadku (--features, --data, --app)
import json  # 🎓 JSON = textový formát dát, ktorý vie prečítať JavaScript
import os  # 🎓 práca s cestami k súborom

import numpy as np  # 🎓 numpy – výpočty s poliami
import pandas as pd  # 🎓 pandas – tabuľky
from sklearn.linear_model import LogisticRegression  # 🎓 model apky
from sklearn.metrics import log_loss  # 🎓 metrika na kontrolu modelu

# 🎓 definícia prepínačov s predvolenými hodnotami; args.features atď. potom obsahujú, čo zadal používateľ
ap = argparse.ArgumentParser()
ap.add_argument("--features", default="jra_features.pkl")  # 🎓 prepínač: cesta k jra_features.pkl
ap.add_argument("--data", default="data_en")  # 🎓 prepínač: priečinok s preloženými CSV
# 🎓 predvolene priečinok, kde je tento skript
ap.add_argument("--app", default=os.path.dirname(os.path.abspath(__file__)))
args = ap.parse_args()  # 🎓 prečítaj, čo zadal používateľ

df = pd.read_pickle(args.features)  # 🎓 výstup notebooku 02
df["year"] = df["date"].dt.year  # 🎓 rok dostihu

# pozície v zákrutách (štýl behu, Power) – nie sú v jra_features.pkl, doplníme z preloženého CSV
# 🎓 načítaj len 4 stĺpce: dostih, číslo koňa, pozícia v 3. a 4. zákrute
corners = pd.read_csv(os.path.join(args.data, "19860105-20210731_race_result_en.csv"),
                      usecols=["race_id", "horse_no", "pos_corner3", "pos_corner4"])
df = df.merge(corners, on=["race_id", "horse_no"], how="left")  # 🎓 pripojenie podľa dostihu a čísla koňa

# konštanty vyhladenia z notebooku 02 (priemer z rokov 1986–1989, K = 3 štarty)
stare = df["year"] <= 1989  # 🎓 maska rokov 1986–1989
# 🎓 priemery z 1986–1989 a K = 3 – rovnako ako v notebooku 02
PRIEMER_VYHRA, PRIEMER_TOP3, K_KON = df.loc[stare, "won"].mean(), df.loc[stare, "top3"].mean(), 3


def distcat(d):  # 🎓 funkcia: vzdialenosť → kategória
    # 🎓 np.select(zoznam podmienok, zoznam výsledkov, predvolené): prvá platná podmienka určí
    #    výsledok. ≤ 1400 m → sprint, ≤ 1800 → mile, ≤ 2400 → medium, inak long (kategórie ako v hre)
    return np.select([d <= 1400, d <= 1800, d <= 2400], ["sprint", "mile", "medium"], "long")


df["distcat"] = distcat(df["distance"])  # 🎓 kategória vzdialenosti pre každý štart
# 🎓 forma koňa v danej kategórii vzdialenosti – rovnaký princíp
#    ako forma na povrchu v notebooku 02 (shift + expanding)
hd = df.groupby(["horse_id", "distcat"])
# 🎓 priemerné umiestnenie v minulých dostihoch tejto kategórie
df["h_distcat_avg_rel"] = hd["rel_place"].transform(lambda s: s.shift(1).expanding().mean())
df["h_distcat_starts"] = hd.cumcount()  # 🎓 počet minulých štartov v tejto kategórii

# 🎓 štýl behu: relatívna pozícia v 3. zákrute (0 = vedie, 1 = posledný); ak chýba, použije sa 4. zákruta
pos = df["pos_corner3"].fillna(df["pos_corner4"])
# 🎓 0 = vedie v zákrute, 1 = posledný
df["corner_rel"] = (pos - 1) / (df["field_size"] - 1)                                   # štýl behu
# 🎓 Power: o koľko pozícií sa kôň zlepšil od 4. zákruty do cieľa, vydelené počtom koní (kladné = predbiehal)
df["gain_rel"] = (df["pos_corner4"] - df["place"].where(df["place"] < 99)) / df["field_size"]   # Power

# 🎓 ďalšie vstupy modelu apky: log počtu štartov, pohlavie a povrch ako 0/1 (ručné one-hot), vzdialenosť v km
df["h_starts_log"] = np.log1p(df["h_starts"])
df["is_female"] = (df["sex"] == "female").astype(float)  # 🎓 1 = kobyla
df["is_gelding"] = (df["sex"] == "gelding").astype(float)  # 🎓 1 = valach
df["is_turf"] = (df["surface"] == "turf").astype(float)  # 🎓 1 = tráva
df["distance_km"] = df["distance"] / 1000  # 🎓 vzdialenosť v kilometroch

# 🎓 HORSE = vlastnosti koňa, RACE = vlastnosti dostihu, RELF =
#    premenné, pre ktoré sa počíta _rank a _diff v dostihu
HORSE = ["h_starts_log", "h_win_rate", "h_top3_rate", "h_prize_log", "h_avg_rel_place_5",
         "h_avg_last3f_rel_5", "h_surface_avg_rel", "h_distcat_avg_rel", "j_win_rate",
         "age", "is_female", "is_gelding", "weight_carried"]
RACE = ["horse_no_rel", "field_size", "distance_km", "is_turf"]  # 🎓 vlastnosti dostihu
# 🎓 premenné na porovnanie so súpermi
RELF = ["h_prize_log", "h_avg_rel_place_5", "h_win_rate", "j_win_rate", "h_avg_last3f_rel_5",
        "h_surface_avg_rel", "h_distcat_avg_rel"]

# ---------- penalizácia za prvý štart na novom povrchu / vzdialenosti (z dát) ----------
# 🎓 Otázka: o koľko horšie dopadne kôň, keď prvýkrát beží na novom povrchu (alebo vzdialenosti)? 1)
#    skus = skúsené kone (aspoň 5 štartov), od roku 1990 2) zaklad = o koľko sa bežne líši umiestnenie
#    v dostihu od priemeru posledných 5 dostihov (pri každom dostihu) 3) pre prvé štarty na danom
#    povrchu: tá istá odchýlka mínus zaklad = zhoršenie navyše; max(0, …) = nikdy nie zlepšenie Apka
#    túto penalizáciu použije, keď pošleme koňa na povrch / vzdialenosť, kde nikdy nebežal.
skus = df[(df["year"] >= 1990) & (df["h_starts"] >= 5)]
# 🎓 bežná odchýlka umiestnenia od formy (všetky dostihy)
zaklad = (skus["rel_place"] - skus["h_avg_rel_place_5"]).mean()
# 🎓 dict comprehension: {kľúč: hodnota for … in …} – pre každý povrch s (turf, dirt) jedno číslo
pen_surf = {s: float(max(0, (g["rel_place"] - g["h_avg_rel_place_5"]).mean() - zaklad))
            for s, g in skus[skus["h_surface_starts"] == 0].groupby("surface")}
# 🎓 to isté pre prvý štart v kategórii vzdialenosti
pen_dist = {c: float(max(0, (g["rel_place"] - g["h_avg_rel_place_5"]).mean() - zaklad))
            for c, g in skus[skus["h_distcat_starts"] == 0].groupby("distcat")}
# 🎓 výpis penalizácií zaokrúhlených na 3 miesta
print("penalizácie:", {k: round(v, 3) for k, v in pen_surf.items()}, {k: round(v, 3) for k, v in pen_dist.items()})

# ---------- model ----------
# 🎓 rovnaké delenie podľa času ako v notebooku 03: učenie 1990–2014, test 2018–2021
d = df[df["year"] >= 1990].copy()
tr, te = d["year"] <= 2014, d["year"] >= 2018  # 🎓 masky: tréning 1990–2014, test od 2018
medians = d.loc[tr, HORSE].median()  # 🎓 mediány len z tréningu (ako SimpleImputer) – uložia sa aj do apky
d[HORSE] = d[HORSE].fillna(medians)  # 🎓 doplnenie chýbajúcich hodnôt mediánmi
g = d.groupby("race_id")  # 🎓 skupiny po dostihoch
for c in RELF:  # 🎓 porovnanie so súpermi v dostihu – rovnako ako v notebooku 02
    d[c + "_rank"] = g[c].rank(pct=True)  # 🎓 percentil v dostihu
    d[c + "_diff"] = d[c] - g[c].transform("mean")  # 🎓 rozdiel od priemeru dostihu
# 🎓 všetky vstupy modelu (13 + 4 + 14 = 31)
FEATS = HORSE + RACE + [c + s for c in RELF for s in ("_rank", "_diff")]
# 🎓 škálovanie „ručne“ (z = (x − priemer) / odchýlka) namiesto
#    StandardScaler – priemer a odchýlku potrebujeme uložiť pre JS
mean, std = d.loc[tr, FEATS].mean(), d.loc[tr, FEATS].std()
Z = ((d[FEATS] - mean) / std).astype(np.float32)  # 🎓 škálované vstupy (float32 šetrí pamäť)
y = d["place_class"].values  # 🎓 správne triedy 1–4
# 🎓 multinomická LR, C = sila regularizácie
lr = LogisticRegression(max_iter=2000, C=0.1).fit(Z[tr.values], y[tr.values])
P = lr.predict_proba(Z[te.values])  # 🎓 pravdepodobnosti na teste
t = d[te].assign(p1=P[:, 0])  # 🎓 testovacie riadky + stĺpec p1 = P(1.)
hit = t.loc[t.groupby("race_id")["p1"].idxmax(), "place_class"].eq(1).mean()  # 🎓 % trafených víťazov na teste
# 🎓 kontrola: log loss a % trafených víťazov na teste
print(f"model apky: test log loss {log_loss(y[te.values], P, labels=[1, 2, 3, 4]):.4f}, trafený víťaz {hit:.1%}")

# ---------- profily Umamusume koní ----------
# 🎓 hs = súhrn kariéry KAŽDÉHO koňa (aspoň 5 štartov) – slúži ako
#    porovnávacia skupina pre staty Speed, Power, Stamina, Wins
hs = df.groupby("horse_id").agg(n=("race_id", "size"), l3=("last3f_rel", "mean"), gain=("gain_rel", "mean"),
                                wr=("won", "mean"))
# 🎓 priemerné umiestnenie na stredných a dlhých tratiach (Stamina)
hs["stam"] = df[df["distcat"].isin(["medium", "long"])].groupby("horse_id")["rel_place"].mean()
hs = hs[hs["n"] >= 5]  # 🎓 len kone s aspoň 5 štartmi


def pct(series, val, higher_better=True):  # 🎓 funkcia: percentil hodnoty val medzi všetkými koňmi
    s = series.dropna()  # 🎓 percentil: aký podiel koní má horšiu hodnotu ako val (0,9 = lepší ako 90 % koní)
    return float((s < val).mean() if higher_better else (s > val).mean())  # 🎓 podiel koní s horšou hodnotou


def style(c):  # 🎓 funkcia: štýl behu z priemernej pozície v zákrute
    # 🎓 štýl behu podľa priemernej relatívnej pozície v zákrute: vpredu → Front Runner, vzadu → End Closer
    if np.isnan(c):
        return "?"  # 🎓 ak pozícia chýba, štýl je neznámy
    # 🎓 4 štýly podľa hraníc 0,2 / 0,4 / 0,6
    return "Front Runner" if c < 0.2 else "Pace Chaser" if c < 0.4 else "Late Surger" if c < 0.6 else "End Closer"


profiles = []  # 🎓 zoznam profilov (1 slovník = 1 kôň)
# 🎓 cyklus cez Umamusume kone; r = všetky štarty koňa
for name, r in df[df["uma_name"].notna()].groupby("uma_name"):
    r = r.sort_values("date")  # 🎓 štarty koňa v časovom poradí
    n = len(r)  # 🎓 počet štartov
    if n < 3:  # 🎓 kone s menej ako 3 štartmi preskočíme (continue = choď na ďalšieho)
        continue  # 🎓 preskoč na ďalšieho koňa
    l3, gain = r["last3f_rel"].mean(), r["gain_rel"].mean()  # 🎓 priemerný finiš a Power za kariéru
    # 🎓 priemerné umiestnenie na stredných a dlhých tratiach
    stam = r.loc[r["distcat"].isin(["medium", "long"]), "rel_place"].mean()
    # 🎓 priemerné relatívne umiestnenie na tráve / dirte; None (v JSON null), ak tam kôň nikdy nebežal
    surf = {s: float(r.loc[r["surface"] == s, "rel_place"].mean()) if (r["surface"] == s).any() else None for s in ["turf", "dirt"]}
    # 🎓 to isté pre 4 kategórie vzdialenosti
    dist = {c: float(r.loc[r["distcat"] == c, "rel_place"].mean()) if (r["distcat"] == c).any() else None
            for c in ["sprint", "mile", "medium", "long"]}
    profiles.append({  # 🎓 profil koňa: všetko, čo apka zobrazuje alebo dáva modelu
        "name": name, "jp": r["horse_name"].iloc[0], "sex": r["sex"].iloc[0],
        "years": f"{r['date'].dt.year.min()}–{r['date'].dt.year.max()}",
        "starts": n, "wins": int(r["won"].sum()), "top3": int(r["top3"].sum()),
        "g1_wins": int(((r["grade"] == "G1") & (r["won"] == 1)).sum()),
        "prize_log": float(np.log1p(r["prize_10k_yen"].sum())),
        # úspešnosť vyhladená rovnako ako v notebooku 02 (tak ju model pozná)
        "win_rate": float((r["won"].sum() + K_KON * PRIEMER_VYHRA) / (n + K_KON)),
        "top3_rate": float((r["top3"].sum() + K_KON * PRIEMER_TOP3) / (n + K_KON)),
        "avg_rel": float(r["rel_place"].mean()), "last3f_rel": None if np.isnan(l3) else float(l3),
        "surf": surf, "dist": dist,
        "surf_n": {s: int((r["surface"] == s).sum()) for s in ["turf", "dirt"]},
        "dist_n": {c: int((r["distcat"] == c).sum()) for c in ["sprint", "mile", "medium", "long"]},
        "jockey": r["jockey"].mode().iloc[0],  # 🎓 mode() = najčastejšia hodnota (najčastejší džokej)
        "jockey_rate": float(r["j_win_rate"].mean()),          # úspešnosť jej džokejov za posledný rok (ako v 02)
        "style": style(r["corner_rel"].mean()),
        # 🎓 staty ako percentily medzi všetkými koňmi: Speed = rýchly finiš (menší
        #    last3f_rel je lepší), Power = predbiehanie v cieľovej rovinke, Stamina =
        #    umiestnenia na dlhších tratiach (menej je lepšie), Wins = podiel výhier
        "stats_p": {"Speed": pct(hs["l3"], l3, higher_better=False), "Power": pct(hs["gain"], gain),
                    "Stamina": pct(hs["stam"], stam, higher_better=False) if not np.isnan(stam) else 0.1,
                    "Wins": pct(hs["wr"], r["won"].mean())},
    })
print(len(profiles), "Umamusume koní")  # 🎓 počet koní v apke

# 🎓 všetko, čo apka potrebuje, v jednom slovníku → model.json
#    (.tolist() / .to_dict() = numpy/pandas → obyčajné zoznamy)
M = {"feats": FEATS, "horse": HORSE, "race": RACE, "relf": RELF,
     "medians": medians.to_dict(), "mean": mean.to_dict(), "std": std.to_dict(),
     "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(), "test_hit": float(hit),
     "pen_surf": pen_surf, "pen_dist": pen_dist, "profiles": profiles}
# 🎓 ensure_ascii=False = japonské znaky ostanú čitateľné
json.dump(M, open(os.path.join(args.app, "model.json"), "w"), ensure_ascii=False)

# ---------- kontrolný výpočet (rovnaký ako logic.js) pre test JS = Python ----------
# 🎓 Pevne zvolený dostih (6 koní, 2 500 m, tráva). Python tu spočíta pravdepodobnosti a uloží ich do check.json;
#    test v JS vypočíta to isté vo funkcii predictRaw a výsledky sa porovnajú (zhoda na 10⁻¹⁶ podľa README).
prof = {p["name"]: p for p in profiles}


def apt_est(p, kind, key, k=2):  # 🎓 funkcia: odhad vhodnosti (rovnaký ako aptEst v logic.js)
    # 🎓 odhad vhodnosti koňa na povrch / vzdialenosť (rovnaké ako aptEst v logic.js): prior =
    #    celková forma koňa + penalizácia za neznámy povrch; ak tam kôň bežal cnt-krát, výsledok
    #    = vážený priemer (cnt · jeho priemer + k · prior) / (cnt + k) – vyhladenie s k = 2
    avg, cnt = (p["surf"][key], p["surf_n"][key]) if kind == "surf" else (p["dist"][key], p["dist_n"][key])
    # 🎓 celková forma + penalizácia za nový povrch / vzdialenosť
    prior = p["avg_rel"] + (pen_surf[key] if kind == "surf" else pen_dist[key])
    # 🎓 bez štartov = prior, inak vážený priemer s k = 2
    return prior if not cnt else (cnt * avg + k * prior) / (cnt + k)


# 🎓 6 koní pevného kontrolného dostihu
names = ["Special Week", "Silence Suzuka", "El Condor Pasa", "Grass Wonder", "Nice Nature", "Twin Turbo"]
rows = []  # 🎓 riadky vstupov
for i, nm in enumerate(names):  # 🎓 i = poradie (štartové číslo − 1), nm = meno
    p = prof[nm]  # 🎓 profil koňa
    # 🎓 rovnaké vstupy, aké skladá horseFeats v logic.js (vek 4 roky, hmotnosť 57 / 55 kg, štartové číslo i + 1)
    rows.append({"h_starts_log": np.log1p(p["starts"]), "h_win_rate": p["win_rate"], "h_top3_rate": p["top3_rate"],
                 "h_prize_log": p["prize_log"], "h_avg_rel_place_5": p["avg_rel"], "h_avg_last3f_rel_5": p["last3f_rel"],
                 "h_surface_avg_rel": apt_est(p, "surf", "turf"), "h_distcat_avg_rel": apt_est(p, "dist", "long"),
                 "j_win_rate": p["jockey_rate"], "age": 4, "is_female": float(p["sex"] == "female"),
                 "is_gelding": float(p["sex"] == "gelding"), "weight_carried": 55 if p["sex"] == "female" else 57,
                 "horse_no_rel": (i + 1) / 6, "field_size": 6, "distance_km": 2.5, "is_turf": 1.0})
R = pd.DataFrame(rows)  # 🎓 tabuľka vstupov kontrolného dostihu
R[HORSE] = R[HORSE].astype(float).fillna(medians)  # 🎓 chýbajúce hodnoty → mediány z tréningu
for c in RELF:  # 🎓 porovnanie so súpermi v tomto dostihu
    R[c + "_rank"] = R[c].rank(pct=True)  # 🎓 percentil v dostihu
    R[c + "_diff"] = R[c] - R[c].mean()  # 🎓 rozdiel od priemeru dostihu
# 🎓 pravdepodobnosti z Pythonu pre ten istý dostih
Pc = lr.predict_proba(((R[FEATS] - mean) / std)[FEATS])   # DataFrame s názvami stĺpcov (ako pri učení)
# 🎓 uloženie mien a pravdepodobností do check.json
json.dump({"names": names, "P": Pc.tolist()}, open(os.path.join(args.app, "check.json"), "w"))

# ---------- index.html = page.html + logic.js + model.json ----------
# 🎓 page.html obsahuje dve značky; replace ich nahradí obsahom
#    model.json a logic.js → jeden samostatný súbor index.html
page = open(os.path.join(args.app, "page.html"), encoding="utf-8").read()
logic = open(os.path.join(args.app, "logic.js"), encoding="utf-8").read()  # 🎓 načítaj text logic.js
# 🎓 vlož model a logiku namiesto značiek v page.html
html = page.replace("/*MODEL*/", json.dumps(M, ensure_ascii=False, separators=(",", ":"))).replace("/*LOGIC*/", logic)
open(os.path.join(args.app, "index.html"), "w", encoding="utf-8").write(html)  # 🎓 ulož výsledok ako index.html
print("hotovo: model.json, check.json, index.html")  # 🎓 záverečný výpis

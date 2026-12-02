// ===== model logic (shared by page and node test) =====
// 🎓 ===== NA UČENIE: čo je v tomto súbore =====
// 🎓 JavaScript (JS) = jazyk, ktorý beží v prehliadači. Tento súbor robí v apke to isté, čo
//    predict_proba v Pythone: zo štatistík koní spočíta P(1.), P(2.), P(3.), P(4.+), potom
//    ich normalizuje v dostihu (Sinkhorn ako v notebooku 03) a nakoniec simuluje dostihy
//    (Monte Carlo) – výsledok behu sa náhodne „vylosuje“ podľa týchto pravdepodobností.
// 🎓 Rýchly ťahák JS: const = premenná, ktorá sa už nezmení; let = premenná, ktorá sa môže meniť; (a, b) => a +
//    b = krátka funkcia (ako lambda v Pythone); podmienka ? A : B = ak platí podmienka, A, inak B; pole.map(f)
//    = použi f na každý prvok; pole.reduce((a, b) => a + b, 0) = súčet prvkov; === = „presne sa rovná“.
// 🎓 hranice kategórií vzdialenosti v metroch (len prehľad, v kóde sa nepoužíva)
const CATS = { sprint: [1000, 1400], mile: [1401, 1800], medium: [1801, 2400], long: [2401, 3600] };
// 🎓 rovnaké hranice ako v build_model.py
function distcat(d) { return d <= 1400 ? "sprint" : d <= 1800 ? "mile" : d <= 2400 ? "medium" : "long"; }

// odhad vhodnosti: vlastný priemer koňa + empirická penalizácia za neznámy povrch/vzdialenosť,
// pri malom počte štartov (n) sa výsledok "zmieša" s týmto odhadom (k = 2 štarty)
// 🎓 rovnaký princíp ako vyhladenie úspešnosti v notebooku 02: (n · vlastný priemer + k · prior) / (n + k)
const SHRINK_K = 2;
// 🎓 funkcia: vhodnosť koňa p; kind = "surf" / "dist", key = napr. "turf" alebo "long"
function aptEst(M, p, kind, key) {
  // 🎓 priemerné umiestnenie koňa na danom povrchu / vzdialenosti
  const avg = kind === "surf" ? p.surf[key] : p.dist[key];
  const n = kind === "surf" ? p.surf_n[key] : p.dist_n[key];  // 🎓 počet jeho štartov tam
  // 🎓 odhad bez dát: celková forma + penalizácia
  const prior = p.avg_rel + (kind === "surf" ? M.pen_surf[key] : M.pen_dist[key]);
  if (!n) return { v: prior, n: 0 };  // 🎓 nikdy tam nebežal → len odhad (celková forma + penalizácia)
  return { v: (n * avg + SHRINK_K * prior) / (n + SHRINK_K), n };  // 🎓 vyhladený odhad a počet štartov
}
// 🎓 premena odhadu (0 = vždy vyhral … 1 = vždy posledný) na známku A až G ako v hre
function aptLetter(v) { for (const [t, g] of [[0.15, "A"], [0.25, "B"], [0.35, "C"], [0.45, "D"], [0.55, "E"], [0.7, "F"]]) if (v < t) return g; return "G"; }

// 🎓 vstupy modelu pre jedného koňa v danom dostihu (rovnaké názvy ako stĺpce v Pythone, objekt = slovník)
function horseFeats(M, p, race, gate, n) {
  const sex = p.sex;  // 🎓 pohlavie z profilu
  const surf = aptEst(M, p, "surf", race.surface).v;  // 🎓 vhodnosť na povrch dostihu
  const dist = aptEst(M, p, "dist", distcat(race.distance)).v;  // 🎓 vhodnosť na vzdialenosť dostihu
  return {  // 🎓 objekt vstupov (kľúč: hodnota) – rovnaké názvy ako v Pythone
    // 🎓 počet štartov (log), úspešnosti
    h_starts_log: Math.log1p(p.starts), h_win_rate: p.win_rate, h_top3_rate: p.top3_rate,
    // 🎓 peniaze (log), priemerné umiestnenie, finiš
    h_prize_log: p.prize_log, h_avg_rel_place_5: p.avg_rel, h_avg_last3f_rel_5: p.last3f_rel,
    // 🎓 vhodnosť na povrch a vzdialenosť, džokej
    h_surface_avg_rel: surf, h_distcat_avg_rel: dist, j_win_rate: p.jockey_rate,
    // 🎓 vek 4 roky pre všetkých, pohlavie ako 0/1
    age: 4, is_female: sex === "female" ? 1 : 0, is_gelding: sex === "gelding" ? 1 : 0,
    weight_carried: sex === "female" ? 55 : 57,  // 🎓 hmotnosť: kobyly 55 kg, ostatní 57 kg
    // 🎓 štartové číslo / počet koní, počet koní, vzdialenosť v km
    horse_no_rel: gate / n, field_size: n, distance_km: race.distance / 1000,
    is_turf: race.surface === "turf" ? 1 : 0,  // 🎓 1 = tráva
  };
}

// 🎓 percentil v dostihu ako pandas rank(pct=True): (počet menších + (počet rovnakých + 1) / 2) / n
function pctRank(vals) { // pandas rank(pct=True), average ties
  const n = vals.length;  // 🎓 počet koní
  return vals.map(v => {  // 🎓 pre každú hodnotu vypočítaj percentil
    let less = 0, eq = 0;  // 🎓 počítadlá menších a rovnakých hodnôt
    // 🎓 prejdi všetky hodnoty a spočítaj menšie a rovnaké
    for (const w of vals) { if (w < v) less++; else if (w === v) eq++; }
    return (less + (eq + 1) / 2) / n;  // 🎓 vzorec percentilu s priemerným poradím pri zhode
  });
}

// 🎓 HLAVNÝ VÝPOČET MODELU = predict_proba logistickej regresie, „ručne“:
function predictRaw(M, field, race) { // field: [{p, gate}]
  const n = field.length;  // 🎓 počet koní
  const rows = field.map(f => horseFeats(M, f.p, race, f.gate, n));  // 🎓 vstupy pre každého koňa v dostihu
  // 🎓 1) chýbajúce hodnoty → medián z tréningu (ako SimpleImputer)
  for (const r of rows) for (const k of M.horse) if (r[k] === null || r[k] === undefined || Number.isNaN(r[k])) r[k] = M.medians[k];
  // 🎓 2) porovnanie so súpermi v dostihu: _rank (percentil) a _diff (rozdiel od priemeru)
  for (const c of M.relf) {
    const v = rows.map(r => r[c]);  // 🎓 hodnoty premennej c u všetkých koní
    const rk = pctRank(v), mean = v.reduce((a, b) => a + b, 0) / n;  // 🎓 percentily a priemer v dostihu
    // 🎓 zapíš _rank a _diff každému koňovi
    rows.forEach((r, i) => { r[c + "_rank"] = rk[i]; r[c + "_diff"] = r[c] - mean; });
  }
  return rows.map(r => {  // 🎓 pre každého koňa vypočítaj 4 pravdepodobnosti
    // 🎓 3) škálovanie z = (x − priemer) / odchýlka, s priemermi a odchýlkami z tréningu
    const z = M.feats.map(k => (r[k] - M.mean[k]) / M.std[k]);
    // 🎓 4) lineárne skóre (logit) pre každú zo 4 tried: intercept + Σ koeficient · z
    const logit = M.coef.map((w, j) => M.intercept[j] + w.reduce((s, wk, i) => s + wk * z[i], 0));
    // 🎓 5) softmax: e^skóre / súčet. Odčítanie maxima (mx) výsledok
    //    nezmení, ale zabráni pretečeniu pri veľkých číslach.
    const mx = Math.max(...logit), e = logit.map(l => Math.exp(l - mx)), s = e.reduce((a, b) => a + b, 0);
    return e.map(x => x / s);  // 🎓 vydeľ súčtom → pravdepodobnosti so súčtom 1
  });
}

// 🎓 Sinkhorn: striedavo upravuj riadky (každý kôň: súčet 1) a
//    stĺpce (v dostihu: 1, 1, 1, n − 3) – ako normalizuj() v 03
function sinkhorn(P, iters = 60) { // rows -> 1, cols -> 1,1,1,n-3
  const n = P.length;  // 🎓 počet koní
  let Q = P.map(r => r.map(x => x + 1e-9));  // 🎓 kópia s malou rezervou 1e-9 (žiadna presná nula)
  const target = [1, 1, 1, Math.max(n - 3, 1e-9)];  // 🎓 cieľové súčty stĺpcov: 1, 1, 1, n − 3
  for (let t = 0; t < iters; t++) {  // 🎓 60 opakovaní
    // 🎓 riadky: každý kôň súčet 1
    Q = Q.map(r => { const s = r.reduce((a, b) => a + b, 0); return r.map(x => x / s); });
    const cs = [0, 1, 2, 3].map(j => Q.reduce((a, r) => a + r[j], 0));  // 🎓 súčty 4 stĺpcov cez všetky kone
    Q = Q.map(r => r.map((x, j) => x * target[j] / cs[j]));  // 🎓 stĺpce: vynásob pomerom cieľ / súčet
  }
  // 🎓 na záver ešte raz riadky na súčet 1
  return Q.map(r => { const s = r.reduce((a, b) => a + b, 0); return r.map(x => x / s); });
}

function predict(M, field, race) {  // 🎓 funkcia, ktorú volá stránka: model + normalizácia
  const raw = predictRaw(M, field, race);  // 🎓 surové pravdepodobnosti z logistickej regresie
  // 🎓 pri aspoň 3 koňoch Sinkhorn, inak surové
  return field.length >= 3 ? sinkhorn(raw) : raw;   // od 3 koní (pri menej sa dostih nedá spustiť)
}

// seeded RNG
// 🎓 generátor náhodných čísel so semienkom (Park–Miller: s = s · 16807 mod 2³¹ − 1). Rovnaké semienko
//    → rovnaká postupnosť čísel medzi 0 a 1 → simulácia sa dá zopakovať (ako random_state v Pythone).
function rng(seed) { let s = seed % 2147483647; if (s <= 0) s += 2147483646; return () => (s = s * 16807 % 2147483647) / 2147483647; }

// Spoločné rozdelenie trojice (1., 2., 3.) tak, aby sedeli VŠETKY šance modelu:
// váha trojice = u1[a]·u2[b]·u3[c], faktory u ladíme (iterative proportional fitting), kým
// pravdepodobnosť "kôň i je k-ty" v simulácii = P[i][k] z modelu.
// 🎓 Prečo: model dáva šance pre každého koňa zvlášť, ale na simuláciu treba vylosovať celé
//    poradie (kto je 1., 2., 3. naraz). Funkcia vypíše všetky trojice rôznych koní (pri 12
//    koňoch 12 · 11 · 10 = 1 320) a nastaví im váhy tak, aby v simulácii vyšli presne šance
//    z tabuľky. cum = priebežné súčty váh, aby sa trojica dala rýchlo losovať.
function buildJoint(P, iters = 40) {
  // 🎓 n koní; u = počiatočné faktory z P(1.), P(2.), P(3.); tri = zoznam trojíc
  const n = P.length, u = P.map(r => r.slice(0, 3)), tri = [];
  // 🎓 všetky trojice (a, b, c) troch rôznych koní, uložené za sebou
  for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) if (b !== a) for (let c = 0; c < n; c++) if (c !== a && c !== b) tri.push(a, b, c);
  // 🎓 T = počet trojíc, w = ich váhy (pole desatinných čísel)
  const T = tri.length / 3, w = new Float64Array(T);
  for (let it = 0; it < iters; it++) {  // 🎓 40 opakovaní úprav
    // 🎓 m[i][k] = pravdepodobnosť, že kôň i je na mieste k pri súčasných váhach; potom u opravíme pomerom P / m
    const m = Array.from({ length: n }, () => [0, 0, 0]); let tot = 0;
    // 🎓 váha každej trojice = u1[a] · u2[b] · u3[c]; tot = súčet
    for (let t = 0; t < T; t++) { const a = tri[3 * t], b = tri[3 * t + 1], c = tri[3 * t + 2]; w[t] = u[a][0] * u[b][1] * u[c][2]; tot += w[t]; }
    // 🎓 m[i][k] = súčet pravdepodobností trojíc, kde je kôň i na mieste k
    for (let t = 0; t < T; t++) { const x = w[t] / tot; m[tri[3 * t]][0] += x; m[tri[3 * t + 1]][1] += x; m[tri[3 * t + 2]][2] += x; }
    // 🎓 oprava faktorov: vynásob pomerom cieľ / skutočnosť
    for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) if (m[i][k] > 0) u[i][k] *= P[i][k] / m[i][k];
  }
  const cum = new Float64Array(T); let acc = 0;  // 🎓 priebežné súčty váh na losovanie
  // 🎓 cum[t] = súčet váh trojíc 0 … t
  for (let t = 0; t < T; t++) { const a = tri[3 * t], b = tri[3 * t + 1], c = tri[3 * t + 2]; acc += u[a][0] * u[b][1] * u[c][2]; cum[t] = acc; }
  return { tri, cum, total: acc };  // 🎓 výsledok: trojice, priebežné súčty, celková váha
}
// 🎓 vyber jeden index z idx s pravdepodobnosťou úmernou váhe w a odstráň ho zo zoznamu (losovanie bez vrátenia)
function pick(idx, w, rand) {
  const tot = idx.reduce((a, i) => a + w[i], 0);  // 🎓 súčet váh zostávajúcich koní
  let u = rand() * tot, k = 0;  // 🎓 náhodné číslo od 0 po tot
  // 🎓 odčítavaj váhy, kým nepadne pod nulu → vybraný index k
  while (k < idx.length - 1 && (u -= w[idx[k]]) > 0) k++;
  return idx.splice(k, 1)[0];  // 🎓 vyber ho a odstráň zo zoznamu
}
// 🎓 jedno celé poradie dostihu: trojicu 1.–2.–3. vylosuje binárnym vyhľadávaním v cum (náhodné číslo 0 až total
//    → prvá trojica, ktorej priebežný súčet ho presiahne), zvyšné kone zoradí losovaním podľa šance na top 3
function sampleOrder(P, rand, J) {
  J = J || buildJoint(P);  // 🎓 ak rozdelenie trojíc nedostaneme, vypočítame ho (|| = „alebo“)
  // 🎓 náhodné číslo 0 až total; hranice binárneho vyhľadávania
  const x = rand() * J.total; let lo = 0, hi = J.cum.length - 1;
  // 🎓 binárne vyhľadávanie prvej trojice s cum ≥ x (>> 1 = celočíselné delenie 2)
  while (lo < hi) { const mid = (lo + hi) >> 1; if (J.cum[mid] < x) lo = mid + 1; else hi = mid; }
  const top = [J.tri[3 * lo], J.tri[3 * lo + 1], J.tri[3 * lo + 2]];  // 🎓 vylosovaná trojica 1.–2.–3.
  // 🎓 ostatné kone; ich váhy = šanca na top 3; poradie začína trojicou
  const idx = P.map((_, i) => i).filter(i => !top.includes(i)), rest = P.map(r => r[0] + r[1] + r[2] + 1e-6), order = top.slice();
  while (idx.length) order.push(pick(idx, rest, rand));  // 🎓 kým zostávajú kone, losuj ďalšieho
  return order;  // 🎓 celé poradie (indexy koní)
}

// 🎓 Monte Carlo = odhad pravdepodobností opakovanou náhodnou simuláciou: 1000 dostihov, spočítame výhry,
//    top 3 a priemerné umiestnenie každého koňa. Pri veľa simuláciách sa podiely priblížia k šanciam modelu.
function monteCarlo(P, sims, seed, J) {
  J = J || buildJoint(P);  // 🎓 rozdelenie trojíc (ak ho nedostaneme, vypočíta sa)
  // 🎓 počítadlá výhier, top 3 a súčtu umiestnení pre každého koňa
  const n = P.length, rand = rng(seed), win = new Array(n).fill(0), top3 = new Array(n).fill(0), pos = new Array(n).fill(0);
  for (let s = 0; s < sims; s++) {  // 🎓 sims simulácií
    const o = sampleOrder(P, rand, J);  // 🎓 jedno vylosované poradie
    // 🎓 zapíš výhru, top 3 a umiestnenie
    o.forEach((h, place) => { if (place === 0) win[h]++; if (place < 3) top3[h]++; pos[h] += place + 1; });
  }
  // 🎓 podiely a priemerné umiestnenie
  return P.map((_, i) => ({ win: win[i] / sims, top3: top3[i] / sims, avg: pos[i] / sims }));
}

// ===== stávky JRA: pravdepodobnosti z Monte Carlo =====
// výplatný podiel JRA (設定払戻率, od 2014): koľko z vsadených peňazí sa vráti víťazom
const BETS = [  // 🎓 typy stávok: id, popis, pravidlo, výplatný podiel JRA, najmenší počet koní
  { id: "win", sk: "Výhra (Win, 単勝)", rule: "kôň vyhrá", rate: 0.80, min: 2 },  // 🎓 Win: víťaz
  // 🎓 Place: kôň v top 3 (pri 5–7 koňoch v top 2)
  { id: "place", sk: "Umiestnenie (Place, 複勝)", rule: "kôň je v top 3 (pri 5–7 koňoch v top 2)", rate: 0.80, min: 5 },
  // 🎓 Bracket Quinella: farebné skupiny 1. a 2. koňa
  { id: "bracket", sk: "Skupiny (Bracket Quinella, 枠連)", rule: "farebné skupiny 1. a 2. koňa, poradie je jedno", rate: 0.775, min: 9 },
  // 🎓 Quinella: 1. a 2. kôň bez poradia
  { id: "quinella", sk: "Dvojica (Quinella, 馬連)", rule: "1. a 2. kôň, poradie je jedno", rate: 0.775, min: 3 },
  // 🎓 Wide: dva kone v top 3
  { id: "wide", sk: "Wide (Quinella Place, ワイド)", rule: "oba kone v top 3", rate: 0.775, min: 4 },
  // 🎓 Exacta: 1. a 2. v poradí
  { id: "exacta", sk: "Dvojica v poradí (Exacta, 馬単)", rule: "1. a 2. kôň presne v poradí", rate: 0.75, min: 3 },
  // 🎓 Trio: top 3 bez poradia
  { id: "trio", sk: "Trojica (Trio, 3連複)", rule: "top 3, poradie je jedno", rate: 0.75, min: 4 },
  // 🎓 Trifecta: top 3 v poradí
  { id: "trifecta", sk: "Trojica v poradí (Trifecta, 3連単)", rule: "1., 2. a 3. presne v poradí", rate: 0.725, min: 4 },
];
// 🎓 z 20 000 simulovaných dostihov spočíta, ako často vyšla každá kombinácia pri každom type stávky,
//    a vráti 3 najčastejšie. Šanca kombinácie = počet / počet simulácií; férový kurz = 1 / šanca.
function betOdds(P, sims, seed, bracketOf, J) {
  J = J || buildJoint(P);  // 🎓 rozdelenie trojíc (ak ho nedostaneme, vypočíta sa)
  // 🎓 počet koní, generátor, počítadlá kombinácií (objekt kľúč → počet)
  const n = P.length, rand = rng(seed), cnt = {};
  const add = (k) => { cnt[k] = (cnt[k] || 0) + 1; };  // 🎓 funkcia: pripočítaj 1 ku kombinácii k
  for (let s = 0; s < sims; s++) {  // 🎓 sims simulácií
    // 🎓 vylosuj poradie; a, b, c = prví traja; Place pri ≤ 7 koňoch platí len pre top 2
    const o = sampleOrder(P, rand, J), [a, b, c] = o, inPlace = n <= 7 ? 2 : 3;
    add("win|" + a);  // 🎓 Win: víťaz
    for (let k = 0; k < inPlace; k++) add("place|" + o[k]);  // 🎓 Place: každý kôň v top 2 / top 3
    // 🎓 Bracket Quinella: skupiny 1. a 2. koňa, zoradené (poradie je jedno)
    const br = [bracketOf(a), bracketOf(b)].sort((x, y) => x - y); add("bracket|" + br.join("-"));
    add("quinella|" + [a, b].sort((x, y) => x - y).join("-"));  // 🎓 Quinella: dvojica 1. a 2. bez poradia
    const t = [a, b, c].sort((x, y) => x - y);  // 🎓 top 3 zoradení podľa čísla (pre stávky bez poradia)
    // 🎓 Wide: každá dvojica z top 3
    add("wide|" + t[0] + "-" + t[1]); add("wide|" + t[0] + "-" + t[2]); add("wide|" + t[1] + "-" + t[2]);
    add("exacta|" + a + ">" + b);  // 🎓 Exacta: 1. a 2. v poradí
    add("trio|" + t.join("-"));  // 🎓 Trio: top 3 bez poradia
    add("trifecta|" + a + ">" + b + ">" + c);  // 🎓 Trifecta: top 3 v poradí
  }
  const out = {};  // 🎓 výsledok: typ stávky → 3 najčastejšie kombinácie
  for (const B of BETS) {  // 🎓 cez všetky typy stávok
    // 🎓 kombinácie tohto typu so šancou = počet / simulácie, zoradené od najčastejšej
    const items = Object.entries(cnt).filter(([k]) => k.startsWith(B.id + "|")).map(([k, v]) => ({ key: k.split("|")[1], p: v / sims })).sort((x, y) => y.p - x.p);
    out[B.id] = items.slice(0, 3);  // 🎓 3 najčastejšie
  }
  return out;  // 🎓 vráť výsledok
}

// 🎓 export funkcií pre test v Node.js (mimo prehliadača); v prehliadači „module“ neexistuje, riadok sa preskočí
if (typeof module !== "undefined") module.exports = { buildJoint, predictRaw, predict, sinkhorn, sampleOrder, monteCarlo, betOdds, distcat, rng, aptEst, aptLetter, BETS };

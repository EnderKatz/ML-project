# 🎓 Na učenie – sprievodca projektom

Táto verzia projektu je určená **na učenie a prípravu na obhajobu**. Kód, výsledky a odovzdané PDF sú rovnaké ako
vo verzii 6 – pribudli len vysvetlivky pre niekoho, kto pozná dostihy, ale nepozná štatistiku, Python ani
strojové učenie.

**Obsah**

0. [Ako s tým pracovať](#0-ako-s-tým-pracovať)
1. [Projekt v jednom obrázku](#1-projekt-v-jednom-obrázku)
2. [Python, ktorý v projekte stretneš](#2-python-ktorý-v-projekte-stretneš)
3. [Slovník štatistiky](#3-slovník-štatistiky)
4. [Slovník strojového učenia](#4-slovník-strojového-učenia)
5. [Prečo sme to robili takto (kľúčové rozhodnutia)](#5-prečo-sme-to-robili-takto-kľúčové-rozhodnutia)
6. [Hlavné čísla a ako ich čítať](#6-hlavné-čísla-a-ako-ich-čítať)
7. [Otázky na obhajobu (s odpoveďami)](#7-otázky-na-obhajobu-s-odpoveďami)
8. [Keď niečo nefunguje](#8-keď-niečo-nefunguje)

---

## 0. Ako s tým pracovať

### Čo je v tejto verzii nové

| súbor / priečinok | čo pribudlo |
|---|---|
| `NA_UCENIE.md` (tento súbor) | sprievodca: veľký obraz, ťaháky, slovník pojmov, „prečo“ rozhodnutí, otázky na obhajobu |
| `na_citanie/*_vedla_seba.pdf` | **kód vedľa vysvetlenia:** vľavo pôvodný kód s číslami riadkov, vpravo vysvetlenie každého príkazu; pri notebookoch aj 🎓 bloky a výstupy (A4 na šírku) |
| `na_citanie/01_EDA.pdf` … `03_modely.pdf` | notebooky tak, ako vyzerajú v Jupyteri – s vysvetlivkami, komentármi v kóde aj výstupmi; aj tento sprievodca ako PDF (všetko aj ako HTML) |
| `notebooky/*.ipynb` | bloky **🎓 Na učenie** (vysvetlenie pojmov a „prečo“) a komentár `# 🎓` **pri každom príkaze** kódu |
| `notebooky/00_preklad_csv.py`, `apka_dream_match/build_model.py`, `logic.js` | komentár `# 🎓` / `// 🎓` pri každom príkaze (`page.html` – len hlavné časti) |

**Kód sa nezmenil ani o znak.** Pri každej bunke a každom skripte sa automaticky overilo, že po odstránení 🎓
komentárov zostane presne pôvodný kód (v Pythone navyše rovnaký syntaktický strom). Výstupy v notebookoch sú preto
platné a kontrolné čísla v README sedia. Pri apke sa overilo, že okomentovaný `logic.js` dáva bit po bite rovnaké
výsledky ako pôvodný a že zostavená stránka vyzerá rovnako.

V notebookoch rozlíšiš:
- **pôvodný text projektu** – bez značky (písaný pre vyučujúceho, stručne),
- **🎓 bloky** – sivé citácie začínajúce „🎓 Na učenie“ – vysvetlenie pre začiatočníka,
- **komentáre `# 🎓`** v kóde – pri každom príkaze: čo robí (pôvodné komentáre bez 🎓 ostali tiež). Kratšie sú na konci
  riadku, dlhšie nad ním.

### Odporúčané poradie

1. Prečítaj si časť 1 tohto súboru (veľký obraz, 5 minút).
2. Otvor `na_citanie/01_EDA_vedla_seba.pdf` – vľavo kód, vpravo čo robí každý riadok; medzi tým 🎓 bloky a grafy.
   Pojmy, ktoré nepoznáš, hľadaj v častiach 3 a 4.
3. To isté s `02_priprava_dat` a `03_modely`; skripty a apka sú v `04_skripty_vedla_seba.pdf`.
4. Časť 5 (prečo rozhodnutia) a časť 7 (otázky) – na zopakovanie pred obhajobou.
5. Ak chceš kód spúšťať: README → „Ako spustiť“, a časť 8 tohto súboru.

Na čítanie stačí PDF. Ak chceš kód meniť a spúšťať, otvor `.ipynb` v Jupyteri alebo vo VS Code.

---

## 1. Projekt v jednom obrázku

```
 Kaggle: 4 CSV súbory po japonsky (1986 – júl 2021)
        │  00_preklad_csv.py – preklad stĺpcov a hodnôt
        ▼
 data_en/…_race_result_en.csv   (1,63 mil. riadkov = štartov, 70 stĺpcov)
        │  01_EDA – spoznať dáta: chyby, chýbajúce hodnoty, extrémy, rozdelenia, súvislosti
        │           → rozhodnutia: čo vyhodiť, čo logaritmovať, na čo si dať pozor
        ▼
        │  02_priprava_dat – čistenie + NOVÉ PREMENNÉ z minulých dostihov
        │           (forma koňa, peniaze, džokej a tréner za 365 dní, porovnanie so súpermi)
        ▼
 jra_features.pkl   (1,57 mil. riadkov, 69 stĺpcov)
        │  03_modely – delenie podľa času, 6 algoritmov, ladenie, nevyvážené triedy,
        │              finálny model, test, kalibrácia, porovnanie s trhom, dôležitosť premenných
        ▼
 výsledok: gradient boosting trafí víťaza v 27,6 % dostihov (náhoda 7,6 %, trh 32,3 %)
        │  build_model.py – jednoduchší model pre prehliadač
        ▼
 apka_dream_match/index.html   (simulácia dostihu Umamusume koní)
```

**Úloha jednou vetou:** pre každého koňa v dostihu odhadnúť pravdepodobnosť, že skončí 1., 2., 3. alebo 4. a horší –
len z toho, čo je známe pred štartom.

**Tri myšlienky, na ktorých stojí celý projekt:**
1. **Nikdy nepozerať do budúcnosti** – premenné len z minulých dostihov, delenie dát podľa času, všetko „učené“ len na tréningu.
2. **Vždy porovnávať s niečím** – s „hlúpym“ modelom (baseline), s náhodou, so stávkovým trhom; a ku každému číslu povedať aj neistotu.
3. **Využiť štruktúru dostihu** – v každom dostihu je presne jeden 1., 2. a 3. (pravidlo C, normalizácia).

---

## 2. Python, ktorý v projekte stretneš

### 2.1 Knižnice

| knižnica | skratka | na čo slúži v projekte |
|---|---|---|
| pandas | `pd` | tabuľky: načítanie CSV, filtrovanie, skupiny (`groupby`), spájanie |
| numpy | `np` | rýchle výpočty s poľami čísel (logaritmus, matice, náhodné čísla) |
| matplotlib | `plt` | kreslenie grafov |
| seaborn | `sns` | štatistické grafy (heatmapa, countplot) postavené na matplotlib |
| scipy | `stats` | štatistické funkcie (z-skóre) |
| scikit-learn | `sklearn` | strojové učenie: modely, úprava dát, metriky, ladenie |

### 2.2 Základy jazyka

| zápis | význam | príklad z projektu |
|---|---|---|
| `x = 5` | premenná (pomenovaná hodnota) | `K_KON = 3` |
| `[a, b, c]` | **zoznam** (list) – poradie záleží, čísluje sa **od 0** | `out_cols[0]` = prvý prvok |
| `{"kľúč": hodnota}` | **slovník** (dict) – vyhľadanie podľa kľúča | `TRACK = {"東京": "Tokyo", …}` |
| `(a, b)` | **dvojica / n-tica** (tuple) – nemenný zoznam | kľúč `("スペシャルウィーク", 1995)` |
| `def f(x): … return y` | **funkcia** – pomenovaný kus kódu | `def ci95(p, n):` |
| `lambda s: …` | krátka funkcia bez mena | `transform(lambda s: s.shift(1).mean())` |
| `for x in zoznam:` | **cyklus** – opakuj pre každý prvok | `for c in corr_cols:` |
| `if …: / elif …: / else:` | podmienka | |
| `A if podmienka else B` | podmienka v jednom výraze | `"data" if … else …` |
| odsadenie (4 medzery) | čo patrí do funkcie / cyklu | |
| `f"text {x:.1%}"` | **f-string** – vloží hodnotu do textu; za `:` je formát | `:.1%` → 27.6%, `:,` → 1,113,800, `:.4f` → 0.6598 |
| `[c for c in zoznam if …]` | **list comprehension** – nový zoznam z vybraných prvkov | stĺpce končiace na `_rank` |
| `a, b = x, y` | priradenie viacerých premenných naraz | `imputer, scaler = …` |
| `f(**slovník)` | rozbalenie slovníka na pomenované parametre | `**gs_hgb.best_params_` |
| `True` / `False` | pravdivostné hodnoty; v počtoch sa správajú ako 1 / 0 | `(df["jump"] == 1).sum()` = počet |
| `#` | komentár – Python ho ignoruje | |

### 2.3 pandas – ťahák

| príkaz | čo robí |
|---|---|
| `pd.read_csv(cesta)` | načíta CSV do tabuľky (DataFrame) |
| `df.shape` | (počet riadkov, počet stĺpcov) |
| `df["stĺpec"]` / `df[["a", "b"]]` | jeden stĺpec (Series) / viac stĺpcov (DataFrame) |
| `df[maska]` | riadky, kde je maska `True`; maska = podmienka, napr. `df["jump"] == 0` |
| `&`, `\|`, `~` | A ZÁROVEŇ, ALEBO, NIE – pri maskách; každú podmienku daj do zátvoriek |
| `df.loc[riadky, stĺpce]` | výber podľa označenia (aj masky); `df.iloc[…]` podľa pozície |
| `df["nový"] = …` | vytvorí / prepíše stĺpec (výpočet prebehne naraz pre všetky riadky) |
| `.isnull()`, `.isna()`, `.notna()` | je / nie je hodnota prázdna (NaN) |
| `.fillna(x)` | doplní prázdne hodnoty |
| `.value_counts()` | koľkokrát sa vyskytuje každá hodnota |
| `.describe()` | opisné štatistiky (počet, priemer, odchýlka, kvartily…) |
| `.mean()`, `.median()`, `.sum()`, `.max()` | priemer, medián, súčet, maximum |
| `.clip(upper=4)` | oreže hodnoty nad 4 na 4 |
| `.astype(int)` | zmení typ (napr. True/False → 1/0) |
| `.sort_values(stĺpec)` | zoradí riadky |
| `.groupby(kľúč)` | rozdelí na skupiny (dostih, kôň, džokej…) |
| `…groupby(…).agg(…)` / `.sum()` / `.mean()` | výsledok: **1 riadok za skupinu** |
| `…groupby(…).transform(…)` | výsledok: hodnota skupiny **pri každom riadku** |
| `.shift(1)` | hodnota z predchádzajúceho riadku (v rámci skupiny) |
| `.cumsum()`, `.cumcount()` | priebežný súčet, poradové číslo v skupine |
| `.rolling(k)` / `.rolling("365D")` | kĺzavé okno: posledných k riadkov / posledných 365 dní |
| `.expanding()` | všetko od začiatku po aktuálny riadok |
| `.rank(pct=True)` | percentil (poradie / počet) |
| `pd.cut`, `pd.qcut` | rozdelenie čísel do intervalov: pevné hranice / rovnako veľké skupiny |
| `pd.get_dummies` | one-hot kódovanie kategórií |
| `df.merge(iná, on=…)` | spojenie dvoch tabuliek podľa spoločného stĺpca (ako VLOOKUP) |
| `.idxmax()` | označenie riadku s najväčšou hodnotou |
| `.values` | čisté numpy pole bez názvov |
| `df.to_pickle` / `pd.read_pickle` | uloženie / načítanie tabuľky v binárnom formáte Pythonu |

### 2.4 numpy – ťahák

| príkaz | čo robí |
|---|---|
| `np.log(x)`, `np.log1p(x)` | prirodzený logaritmus; log(1 + x) – zvládne aj nulu |
| `np.where(podmienka, a, b)` | pre každý prvok: ak platí podmienka, *a*, inak *b* |
| `np.clip(x, dolná, horná)` | ohraničenie hodnôt (napr. aby pravdepodobnosť nebola presne 0) |
| `P[:, 0]` | matica: všetky riadky (`:`), stĺpec 0 |
| `P[:, :3].sum(axis=1)` | súčet prvých 3 stĺpcov v každom riadku |
| `np.column_stack`, `np.hstack`, `np.vstack` | poskladanie stĺpcov / matíc vedľa seba / pod seba |
| `np.random.RandomState(42)` | generátor náhodných čísel so **semienkom** – pri každom spustení rovnaké „náhodné“ čísla |

### 2.5 scikit-learn – jeden vzor pre všetko

```python
model = HistGradientBoostingClassifier(learning_rate=0.05)   # 1) vytvor (nastav hyperparametre)
model.fit(X_trening, y_trening)                              # 2) nauč na tréningu
P = model.predict_proba(X_test)                              # 3) pravdepodobnosti pre nové dáta
```

Pomocníci na úpravu dát majú rovnaký vzor: `fit` (nauč sa medián / priemer **z tréningu**) → `transform`
(použi na ľubovoľné dáta). `fit_transform` = oboje naraz – **len na tréningu**.

---

## 3. Slovník štatistiky

### Opis dát

- **Priemer (mean)** – súčet / počet. Citlivý na extrémy.
- **Medián** – prostredná hodnota po zoradení; polovica dát je menšia, polovica väčšia. Extrémy ho nepohnú
  (z hodnôt 1, 2, 3, 4, 1000 je medián 3, priemer 202).
- **Kvantil / percentil / kvartil** – 90. percentil = hodnota, pod ktorou je 90 % dát. Kvartily: Q1 = 25. percentil,
  Q2 = medián, Q3 = 75. percentil. **Decil** = 10 % dát.
- **Smerodajná odchýlka (std)** – typická vzdialenosť hodnôt od priemeru. **Rozptyl** = jej druhá mocnina.
- **Rozdelenie** – ako sú hodnoty rozložené (ktoré sú časté, ktoré zriedkavé); vidno ho na **histograme**.
- **Normálne (Gaussovo) rozdelenie** – symetrická „zvonová“ krivka; ~68 % hodnôt do 1 smerodajnej odchýlky od priemeru,
  ~95 % do 2, ~99,7 % do 3.
- **Šikmosť (skewness)** – miera nesymetrie: 0 = symetrické, kladná = dlhý chvost doprava (kurz: 2,94, po logaritme 0,12).
- **Podiel = priemer stĺpca 0/1.** Priemer stĺpca `won` je podiel výhier – najčastejší trik v projekte.

### Odľahlé hodnoty (outliery)

- **Outlier** – hodnota výrazne iná ako ostatné. Môže to byť chyba, ale aj reálna zriedkavá udalosť.
- **Boxplot** – krabica Q1–Q3, čiara = medián, fúzy do 1,5 × IQR, body za nimi = outliery.
- **IQR** (medzikvartilové rozpätie) = Q3 − Q1. Pravidlo: outlier je pod Q1 − 1,5·IQR alebo nad Q3 + 1,5·IQR.
- **z-skóre** = (hodnota − priemer) / smerodajná odchýlka; outlier pri |z| > 3. Predpokladá približne normálne
  rozdelenie, pri zošikmených dátach je menej vhodné.

### Vzťahy medzi premennými

- **Korelácia (Pearsonova, r)** – sila **lineárneho** vzťahu, od −1 do +1. Vzťah v tvare U môže mať r ≈ 0.
- **Súvis ≠ príčina** – dve veci môžu ísť spolu kvôli tretej (**mätúca premenná**, confounder). Príklad v EDA:
  vonkajšie boxy „vyhrávajú menej“ aj preto, že sú hlavne vo veľkých dostihoch → index očistený o počet koní.
- **R² (koeficient determinácie)** – podiel rozptylu premennej, ktorý vysvetlí regresia (0 = nič, 1 = všetko).
- **Multikolinearita** – vstupné premenné sa dajú vypočítať jedna z druhej. Kazí výklad koeficientov lineárneho
  modelu, presnosti predikcie väčšinou nie.
- **VIF** (variance inflation factor) = 1 / (1 − R²), kde R² je z regresie premennej na ostatné premenné.
  1 = nezávislá, nad 5–10 = silná multikolinearita.

### Transformácie

- **Logaritmus** – mení podiely na rozdiely (zdvojnásobenie je vždy rovnako veľký krok); „stlačí“ dlhý chvost doprava.
  `log1p(x) = log(1 + x)` funguje aj pre nulu.
- **Štandardizácia (škálovanie)** – z = (x − priemer) / odchýlka; každý stĺpec má potom priemer 0 a odchýlku 1.

### Pravdepodobnosť a neistota

- **Pravdepodobnosť** – číslo od 0 do 1 (0 % – 100 %), ako často čakáme, že udalosť nastane.
- **Vzorka** – časť dát. Výsledok na vzorke sa líši od výsledku na iných dátach → **neistota**.
- **Semienko náhody (random_state, seed)** – pevný začiatok generátora náhodných čísel, aby sa výsledok dal zopakovať.
- **95 % interval spoľahlivosti** – rozsah, v ktorom je skutočná hodnota s 95 % istotou. Pre podiel *p* z *n*
  pokusov: ± 1,96 · √(*p*(1 − *p*)/*n*). Čím viac dát, tým užší.
- **Bootstrap** – odhad neistoty opakovaným náhodným výberom s opakovaním z vlastných dát (2 000-krát); 2,5. a 97,5.
  percentil výsledkov = 95 % interval. **Párový**: oba modely na tých istých výberoch, počíta sa rozdiel.
  **Po dostihoch**: vyberajú sa celé dostihy, lebo kone v dostihu nie sú nezávislé.
- **Štatisticky preukázateľný rozdiel** – 95 % interval rozdielu neobsahuje 0, teda rozdiel pravdepodobne nie je len
  náhoda. Neznamená, že je rozdiel veľký.
- **Percentuálny bod (p. b.)** – rozdiel dvoch percent: 26 % → 27,6 % = +1,6 p. b. (relatívne +6 %).
- **Vyhladenie (shrinkage)** – pri malom počte pozorovaní posunúť odhad k priemeru:
  (výhry + K · priemer) / (štarty + K). Chráni pred „100 % z 1 štartu“.
- **Monte Carlo** – odhad pravdepodobností veľkým počtom náhodných simulácií (apka: 1 000 alebo 20 000 dostihov).

---

## 4. Slovník strojového učenia

### Základ

- **Strojové učenie (ML)** – počítač sa pravidlá nenaučí od nás, ale **z príkladov** (dát).
- **Učenie s učiteľom (supervised)** – pri učení poznáme správne odpovede (umiestnenie).
- **Klasifikácia** (výstup = trieda, tu 1 / 2 / 3 / 4+) vs. **regresia** (výstup = ľubovoľné číslo, napr. čas).
- **Pozorovanie** – riadok (1 kôň v 1 dostihu). **Features (X)** – vstupné premenné. **Target (y)** – cieľová premenná.
- **Model** – funkcia X → y (u nás X → 4 pravdepodobnosti), ktorej parametre sa nastavia učením.

### Dáta pre model

- **Trénovacia množina** – na nej sa model učí (1990–2014).
- **Validačná množina** – podľa nej sa rozhoduje (algoritmus, hyperparametre, prístup k triedam) (2015–2017).
- **Testovacia množina** – len na konečné vyhodnotenie; žiadne rozhodnutie podľa nej (2018–2021).
- **Delenie podľa času** – učíme sa na minulosti, testujeme na budúcnosti, ako v reálnom použití.
- **Data leakage (únik dát)** – model pri učení vidí informáciu, ktorú by v čase predpovede nemal → výsledky sú
  falošne dobré.
- **Data drift (posun v čase)** – premenná zmení význam (Listed od 2019, iné meranie `last_3f_sec` do 1993).
- **Feature engineering** – tvorba nových premenných z existujúcich dát (celý notebook 02).
- **Imputácia** – doplnenie chýbajúcich hodnôt (tu mediánom z tréningu, `SimpleImputer`).
- **One-hot (dummy) kódovanie** – kategória → stĺpce 0/1. **Dummy pasca**: všetky stĺpce kategórie dávajú súčet 1,
  preto sa jeden vynecháva (`drop_first=True`).

### Modely

- **Logistická regresia** – vážený súčet premenných → skóre pre každú triedu → **softmax** → pravdepodobnosti.
  Lineárna, rýchla, dobre kalibrovaná.
- **Softmax** – P(*k*) = e^skóre_k / Σ e^skóre; z ľubovoľných čísel urobí kladné pravdepodobnosti so súčtom 1.
- **Rozhodovací strom** – séria otázok áno/nie; v liste je podiel tried z tréningu.
- **Random Forest** – veľa stromov na náhodných výberoch dát a premenných, výsledok = priemer.
- **Gradient boosting (HGB)** – stromy sa pridávajú postupne, každý opravuje chyby doterajšieho modelu (smer, v ktorom
  klesá log loss = gradient). „Hist“ = hodnoty sa zoskupia do 255 košov → rýchle aj na milióny riadkov.
- **KNN** – predpoveď podľa *k* najpodobnejších pozorovaní z tréningu.
- **Naive Bayes** – predpokladá nezávislosť premenných pri danej triede; pri závislých premenných zlé pravdepodobnosti.
- **Parameter vs. hyperparameter** – parametre sa model naučí sám (koeficienty, otázky v strome); hyperparametre
  nastavujeme my (C, learning_rate, max_leaf_nodes).
- **Regularizácia** – trest za zložitosť (veľké koeficienty) proti preučeniu. V LR ju riadi `C` (menšie C = silnejší trest).
- **Preučenie (overfitting)** – model sa naučí aj náhodný šum tréningu; na nových dátach je horší.
  **Podučenie (underfitting)** – model je príliš jednoduchý a nezachytí ani skutočné vzťahy.
- **Learning rate** – ako veľkým krokom každý nový strom opravuje chybu (menší = pomalšie, ale presnejšie).
- **Early stopping** – zastaví pridávanie stromov, keď sa výsledok na odloženej časti dát prestane zlepšovať.

### Ladenie

- **Grid search** – vyskúšanie všetkých kombinácií hyperparametrov z mriežky.
- **Krížová validácia (cross-validation)** – dáta sa rozdelia na k častí, model sa k-krát učí na k − 1 a hodnotí na
  zvyšnej. Nerešpektuje časové poradie (učí sa aj na rokoch po hodnotenej časti), preto sa na časové dáta nehodí.
- **PredefinedSplit** – vlastné, pevné rozdelenie na tréning (−1) a validáciu (0) pre GridSearchCV.

### Hodnotenie

- **Baseline** – jednoduchý referenčný model, ktorý musí skutočný model prekonať („vždy 4.+“, „1/počet koní“, náhoda).
- **Accuracy** – podiel správnych odpovedí. Pri nevyvážených triedach klame.
- **Precision** – z označených za víťaza, koľkí naozaj vyhrali. **Recall** – z víťazov, koľkých model označil.
- **F1** – harmonický priemer precision a recall. **F1 macro** – priemer F1 cez triedy (každá trieda rovnako).
- **Konfúzna matica** – tabuľka skutočná trieda × predpovedaná trieda; pri `normalize="true"` je na diagonále recall.
- **Log loss** – priemer −log(pravdepodobnosť, ktorú model dal tomu, čo naozaj nastalo). Menej = lepšie. Trestá sebaisté omyly.
- **Kalibrácia** – či predpovedané pravdepodobnosti sedia so skutočnými podielmi (z koní s 20 % vyhrá ~20 %).
- **% trafených víťazov** – v koľkých dostihoch vyhral kôň s najvyššou P(1.).
- **Top 3 prekryv** – koľko z 3 koní, ktoré model postaví na prvé 3 miesta, naozaj skončilo v top 3.

### Nevyvážené triedy

- **Nevyvážené triedy** – jedna trieda výrazne prevláda (78 % „4.+“).
- **class_weight="balanced"** – chyby na zriedkavých triedach sa pri učení násobia väčšou váhou.
- **Pravidlo C** – v každom dostihu zoradiť kone podľa P(1.): prvý = 1., druhý = 2., tretí = 3., ostatní = 4.+.
- **Normalizácia v dostihu (Sinkhorn)** – striedavé delenie riadkov a stĺpcov, kým každý kôň má súčet 1 a v dostihu
  je súčet P(1.) = P(2.) = P(3.) = 1.

### Výklad modelu

- **Permutation importance** – o koľko sa zhorší log loss, keď hodnoty premennej náhodne zamiešame medzi koňmi.
- **Rodiny premenných** – skupiny stĺpcov s tou istou informáciou (`h_win_rate`, `_rank`, `_diff`); miešajú sa naraz,
  inak by si model informáciu „dotiahol“ z iného člena rodiny.

---

## 5. Prečo sme to robili takto (kľúčové rozhodnutia)

**Prečo 4 triedy a nie predpoveď presného umiestnenia (1 – 18)?**
Pre zadné miesta je málo dát a nikoho nezaujíma rozdiel medzi 11. a 12. miestom; zaujíma nás víťaz a top 3. Štyri
triedy s pravdepodobnosťami dávajú šance, ktoré sa dajú vyhodnotiť (log loss, kalibrácia) aj použiť (apka).
*(02, krok 3)*

**Prečo nedelíme dáta náhodne (`train_test_split`)?**
(1) Model by sa učil aj na budúcich rokoch a testoval na minulých – to v reálnom živote nejde. (2) Kone z toho istého
dostihu by skončili v tréningu aj v teste. *(03, časť 2)*

**Prečo validácia aj test, nestačí jedno?**
Ak podľa množiny vyberáme (algoritmus, hyperparametre), výsledok na nej je mierne optimistický – vybrali sme to, čo
na nej náhodou vyšlo najlepšie. Test, podľa ktorého sme nič nevyberali, dá poctivý odhad. *(03, úvod)*

**Prečo nestačí accuracy?**
„Vždy 4. a horší“ má accuracy 78 % a nevie nič. Pri nevyvážených triedach treba log loss, % víťazov, F1. *(01, bod 3)*

**Prečo je hlavná metrika log loss?**
Hodnotí pravdepodobnosti, nie len jeden tip; trestá sebaisté omyly; dá sa porovnať s baseline. Model je určený na
šance (aj v apke), takže kvalita čísel je dôležitejšia ako jeden tip. *(03, časť 3)*

**Prečo nemažeme outliery?**
Väčšina mala reálne vysvetlenie (outsider s kurzom 300, kôň, ktorý dokráčal do cieľa). Mazanie riadkov by navyše
„rozbilo“ dostihy. Zošikmené premenné logaritmujeme; skutočnú chybu (`last_3f_sec` 1986–1993) označíme ako chýbajúcu.
*(01, bod 5)*

**Prečo logaritmus kurzu a prémií?**
Silne zošikmené rozdelenie; dôležitý je pomer (2 vs. 4), nie absolútny rozdiel (200 vs. 400). *(01, bod 6)*

**Prečo `shift(1)` a „súčet mínus aktuálny dostih“?**
Aby každá premenná obsahovala len výsledky **pred** dostihom (žiadny únik dát). Overené na Special Week. *(02, krok 4)*

**Prečo vyhladená úspešnosť a prečo priemer z rokov 1986–1989?**
Kôň s 1 štartom a 1 výhrou nemá 100 % šancu. Priemer z 1986–1989 je pred všetkými hodnotenými dostihmi – hlavnému
modelu by stačil aj priemer z tréningu, ale „stroj času“ hodnotí roky 1991–1993. K = 3 a K = 20 sú zvolené ručne.
*(02, krok 4)*

**Prečo džokej a tréner za 365 dní, nie za celú kariéru?**
Súčty za kariéru s rokmi stále rastú, v teste by boli mimo rozsahu tréningu (posun v čase). Za rok majú rovnaký
význam v každom roku a zachytia aj aktuálnu formu. Okno končí pred dňom dostihu. *(02, krok 5)*

**Prečo kurzy nie sú vstupom hlavného modelu?**
Chceme vedieť, koľko sa dá predpovedať z histórie, bez „opisovania“ od stávkarov. Kurzy slúžia ako benchmark a
v časti 9 ako doplnkový model. Kurzy v dátach sú navyše konečné (po uzavretí stávok). *(03, časť 1 a 9)*

**Prečo gradient boosting? A prečo aj logistická regresia?**
HGB mal najlepší log loss, bol rýchly a na celom tréningu je štatisticky lepší ako LR (+1,5 p. b. víťazov na
validácii, +1,6 na teste). LR je jednoduchý lineárny referenčný model – rozdiel ukazuje, koľko pridávajú nelineárne
vzťahy. *(03, časti 4, 6, 7)*

**Prečo ladenie hyperparametrov skoro nič neprinieslo – je to problém?**
Nie, aj to je výsledok: celý grid sa líšil o ~0,35 % log loss. Výsledok stojí na premenných a množstve dát;
predvolené nastavenia moderných algoritmov sú dobré. *(03, časť 5)*

**Prečo nie `class_weight="balanced"`?**
Poradie koní nezlepšil (víťazi 27,6 % → 26,7 %), len posunul hranicu, kedy model povie „1. miesto“. Lepšie je využiť
štruktúru dostihu – pravidlo C. *(03, časť 6)*

**Prečo normalizácia v dostihu?**
Súčet P(1.) v dostihu bol od 0,74 do 1,32, hoci víťaz je vždy jeden. Normalizácia zlepšila log loss na validácii
z 0,6471 na 0,6444 – viac než celé ladenie. *(03, časť 6)*

**Prečo bootstrap po dostihoch, a nie obyčajný interval?**
Kone v dostihu nie sú nezávislé a pri porovnaní dvoch modelov na tých istých dostihoch nás zaujíma rozdiel –
párový bootstrap po dostihoch rešpektuje oboje. *(03, časť 3)*

**Prečo je log loss na teste horší ako na validácii, ak to nie je preučenie?**
V teste je v dostihoch menej koní (13,9 vs. 14,4) → triedy 1.–3. tvoria väčší podiel a predpovedať je ťažšie. Baseline
sa zhoršil rovnako; relatívne zlepšenie oproti baseline je v oboch obdobiach takmer rovnaké (12,2 % vs. 12,3 %).
*(03, časť 7)*

**Prečo je trh lepší?**
Hypotéza (nemerané): trh pozná tréningy, paddock, rodokmeň, správy zo stajne – informácie, ktoré v dátach nie sú.
História koňa však k trhu pridáva malú, štatisticky preukázateľnú informáciu. *(03, časť 9)*

**Prečo nevadí multikolinearita (VIF až 30)?**
Kazí výklad koeficientov, nie presnosť predpovede. Koeficienty LR preto nevykladáme a dôležitosť meriame po rodinách
premenných. *(01, bod 8; 03, časti 2 a 10)*

**Prečo je finálny model naučený na 1990–2017?**
Keď už validáciu na rozhodovanie nepotrebujeme, je škoda nevyužiť 3 najnovšie roky – sú najbližšie testu. *(03, časť 7)*

---

## 6. Hlavné čísla a ako ich čítať

| číslo | čo znamená | s čím ho porovnať |
|---|---|---|
| 1 566 522 štartov, 69 stĺpcov | dáta po vyčistení (notebook 02) | – |
| 67 premenných | vstup modelu po one-hot kódovaní | – |
| 1 113 800 / 144 156 / 166 526 | štarty v tréningu / validácii / teste | 78 % / 10 % / 12 % |
| learning_rate 0,05, 15 listov | najlepšie hyperparametre HGB (GridSearch) | predvolené 0,1 a 31 sú horšie len o 0,0012 |
| 543 kôl × 4 = 2 172 stromov | veľkosť finálneho HGB (early stopping) | max. 1 000 kôl |
| **log loss 0,660** | HGB na teste (menej = lepšie) | baseline 1/n 0,751 → **o 12,2 % lepší**; LR 0,669 |
| **27,6 % ± 0,8** | HGB trafí víťaza | náhoda 7,6 %, LR 26,0 %, **trh 32,3 %** |
| HGB − LR: +1,6 p. b. [+1,0; +2,2] | rozdiel v % víťazov, 95 % interval | interval neobsahuje 0 → preukázateľne lepší |
| 1,45 z 3 | top 3 prekryv | náhoda 0,68, trh 1,58 |
| F1 macro 0,356 | klasifikácia pravidlom C | „vždy 4.+“ 0,22; náhodné poradie 0,25 (validácia) |
| accuracy 0,714 | pravidlo C | „vždy 4.+“ 0,785 – nižšia accuracy je tu v poriadku |
| kalibrácia do 2 p. b. | šanca na top 3 sedí so skutočnosťou | šanca na výhru sedí do 30 %, nad tým ju model mierne podceňuje |
| 0,2046 / 0,2179 / 0,2042 | log loss šance na výhru: trh / náš model / náš model + kurzy | model + kurzy je lepší ako trh, interval nad 0 |
| ROI −23,8 % | stávka 100 ¥ na tip modelu v každom dostihu | favorit −22,4 %; JRA si berie 20 % |

---

## 7. Otázky na obhajobu (s odpoveďami)

Skús najprv odpovedať sám, až potom si prečítaj odpoveď.

**1. Vysvetli jednoducho, ako funguje gradient boosting.**
> Začne jednoduchým odhadom (podiel tried) a postupne pridáva malé rozhodovacie stromy. Každý nový strom sa učí opraviť
> chyby doterajšieho modelu – presnejšie, posunúť predpovede smerom, v ktorom najrýchlejšie klesá log loss (gradient).
> Príspevok stromu sa zmenší vynásobením learning rate (0,05). Pri 4 triedach pribudnú v každom kole 4 stromy. Early
> stopping zastaví učenie, keď sa výsledok na odložených 10 % tréningu 10 kôl nezlepší (u nás po 543 kolách).

**2. Čím sa líši od Random Forest?**
> Random Forest stavia stromy nezávisle na náhodných výberoch dát a spriemeruje ich. Boosting ich stavia postupne a každý
> nadväzuje na chyby predchádzajúcich.

**3. Čo je log loss a prečo ho používate?**
> Priemer −log pravdepodobnosti, ktorú model dal skutočnému výsledku. Hodnotí kvalitu pravdepodobností, nie len jeden
> tip, a tvrdo trestá sebaisté omyly. Náš 0,660 je o 12,2 % lepší ako baseline, ktorý pozná len počet koní (0,751).

**4. Čo je data leakage a kde ste mu predchádzali?**
> Únik informácie, ktorú by model v čase predpovede nemal. Predchádzali sme mu na troch miestach: premenné len
> z minulých dostihov (`shift`, okno 365 dní končiace pred dňom dostihu), delenie dát podľa času a `fit` imputera,
> scalera aj modelu len na trénovacích dátach.

**5. Aký je rozdiel medzi validačnou a testovacou množinou?**
> Podľa validačnej sme sa rozhodovali (algoritmus, hyperparametre, pravidlo C, normalizácia). Testovaciu sme použili
> len na konečné vyhodnotenie – podľa nej sme nič nemenili, preto je odhad poctivý.

**6. Prečo škálujete dáta a prečo `fit` len na tréningu?**
> LR (regularizácia) a KNN (vzdialenosti) sú citlivé na jednotky premenných. Priemer a odchýlku berieme len
> z tréningu, aby do učenia nepresiakla informácia z validácie alebo testu.

**7. Čo je one-hot kódovanie a dummy pasca?**
> Kategória sa prevedie na stĺpce 0/1 (jeden na hodnotu). Ak by sme nechali všetky, ich súčet je vždy 1 – dokonalá
> multikolinearita; preto jeden vynecháme (`drop_first=True`).

**8. Čo je regularizácia a čo znamená parameter C?**
> Trest za veľké koeficienty, ktorý bráni preučeniu. Menšie C = silnejší trest = jednoduchší model. U nás sa hodnoty C
> líšili o menej ako 0,0002 v log loss – pri stovkách tisíc riadkov regularizácia skoro nič nemení.

**9. Čo robí GridSearchCV a prečo `PredefinedSplit`?**
> Vyskúša všetky kombinácie hyperparametrov a vyberie najlepšiu podľa metriky (log loss). Obyčajná krížová validácia
> nerešpektuje čas – v tréningu by boli aj roky po hodnotenej časti, teda model by sa učil na budúcnosti; `PredefinedSplit` určí pevné časové
> delenie tréning 1990–2014 → validácia 2015–2017.

**10. Vysvetli precision a recall na víťazoch.**
> Recall: z koní, ktoré naozaj vyhrali, koľkých model označil za víťaza. Precision: z koní, ktoré model označil za
> víťaza, koľkí naozaj vyhrali. Pri pravidle C sú obe 28 %, lebo model označí v každom dostihu presne jedného víťaza.

**11. Prečo je accuracy s pravidlom C (71 %) nižšia ako „vždy 4.+“ (78,5 %), a predsa je model lepší?**
> „Vždy 4.+“ nikdy nepredpovie 1., 2. ani 3. miesto – je bezcenný (F1 macro 0,22). Pravidlo C v každom dostihu povie
> 1., 2. a 3. miesto, niekedy sa pomýli, preto accuracy klesne, ale F1 macro stúpne na 0,356 a víťaza trafí
> 3,7× častejšie ako náhoda.

**12. Čo je kalibrácia a je váš model kalibrovaný?**
> Či predpovedané šance sedia so skutočnosťou. Šanca na top 3 sedí do 2 p. b. v celom rozsahu, šanca na výhru do 30 %;
> nad 30 % ju model mierne podceňuje (34 % predpovedané vs. 37 % skutočné).

**13. Čo je bootstrap a prečo párový a po dostihoch?**
> Opakovaný náhodný výber s opakovaním z vlastných dát, z ktorého vidno, ako by výsledok kolísal. Po dostihoch, lebo
> kone v dostihu nie sú nezávislé; párový, lebo oba modely hodnotíme na tých istých dostihoch, čím sa odfiltruje
> rôzna obťažnosť dostihov.

**14. Čo je permutation importance a prečo je „úspešnosť koňa“ tak nízko?**
> Zhoršenie log loss po náhodnom zamiešaní premennej. Úspešnosť koňa je nízko, lebo jej informáciu čiastočne nesú aj
> iné rodiny (forma, peniaze) a lebo s výhrou súvisí slabšie, než by sme čakali – úspešné kone bežia vo vyšších
> triedach proti silnejším súperom.

**15. Čo je VIF a čo ste s ním robili?**
> 1 / (1 − R²) z regresie premennej na ostatné. Ukázal multikolinearitu (horse_no a bracket, rodiny `_rank` / `_diff`).
> Kvôli VIF sme premenné nevyhadzovali – nevadí predikcii; koeficienty LR nevykladáme a dôležitosť meriame po rodinách.

**16. Ako ste identifikovali outliery a čo ste s nimi spravili?**
> Boxploty, IQR (1,5 × IQR) a z-skóre (|z| > 3). Väčšinou išlo o reálne udalosti, preto sme ich nechali a zošikmené
> premenné logaritmovali. Jediná skutočná chyba – iné meranie `last_3f_sec` v rokoch 1986–1993 – sa označila ako
> chýbajúca.

**17. Ako ste riešili chýbajúce hodnoty?**
> Podľa významu: neštartujúce kone vyhodené, chýbajúca prémia = 0, chýbajúci grade = „none“, chýbajúca história
> debutanta → medián z tréningu (`SimpleImputer`).

**18. Čo je softmax?**
> Funkcia, ktorá z 4 ľubovoľných skóre urobí 4 kladné pravdepodobnosti so súčtom 1: e^skóre / súčet e^skóre.
> Používa ju multinomická logistická regresia (aj v apke v JavaScripte).

**19. Prečo Naive Bayes zlyhal (log loss 6,5)?**
> Predpokladá nezávislosť premenných pri danej triede a normálne rozdelenie – naše premenné sú silne závislé (rodiny)
> a one-hot stĺpce normálne nie sú. Kone zoradí slušne (víťaz 24,8 %), ale čísla pravdepodobností nesedia.

**20. Dá sa s modelom zarobiť na stávkach?**
> Nie: stávka na tip modelu má ROI −23,8 % (favorit −22,4 %). JRA si berie 20 % a model sám je horší ako trh. Model
> s kurzami je síce mierne lepší ako trh, ale rozdiel je veľmi malý, jeho ROI sme nemerali a kurzy v dátach sú
> konečné (po uzavretí stávok) – takto by sa reálne staviť ani nedalo.

**21. Čo by ste zlepšili?**
> Rodokmeň a trieda dostihu (povýšenie / zostup) ako premenné; ladenie na viacerých časových rezoch a na celom
> tréningu; modely, ktoré priamo radia kone v dostihu (ranking); rekalibrácia šance na výhru nad 30 %;
> nechať HGB pracovať s chýbajúcimi hodnotami priamo.

**22. Čo je v projekte nové oproti cvičeniam?** (zadanie to hodnotí)
> Časové delenie s `PredefinedSplit`, HistGradientBoosting s early stopping, kĺzavé okná v čase (`rolling("365D")`),
> vyhladenie úspešností, porovnanie so súpermi v dostihu, Sinkhornova normalizácia, párový bootstrap po dostihoch,
> kalibrácia, permutation importance po rodinách, porovnanie so stávkovým trhom, VIF počítaný podľa definície
> a apka s modelom prepísaným do JavaScriptu (Monte Carlo simulácia).

---

## 8. Keď niečo nefunguje

| chyba / situácia | príčina a riešenie |
|---|---|
| `FileNotFoundError: data_en/…` | notebook beží v priečinku `notebooky/` – priečinok `data_en/` musí byť tam (README, krok 3) |
| `FileNotFoundError: jra_features.pkl` | najprv treba spustiť notebook 02 (uloží súbor do `notebooky/`) |
| `NameError: name 'df' is not defined` | bunky treba spúšťať od začiatku v poradí (v Jupyteri „Run All“) |
| iné čísla v posledných desatinných miestach | iné verzie knižníc – pozri `requirements.txt` |
| v časti 5 notebooku 03 iná vzorka | generátor `rng` z časti 4 pokračuje ďalej – treba spustiť aj časť 4 |
| spadnutý kernel, `MemoryError` | málo pamäte (treba ~8 GB) – zavri iné programy; apku nespúšťaj súčasne s notebookom 03 |
| žlté varovania (`FutureWarning`, `UserWarning`) | nie sú chyby, výpočet prebehol |
| notebook 03 beží dlho | normálne ~30 min (2 jadrá); najdlhšie trvá GridSearch a učenie na celom tréningu |

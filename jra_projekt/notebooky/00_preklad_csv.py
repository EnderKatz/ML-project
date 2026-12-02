"""Preklad 4 CSV súborov z Kaggle datasetu JRA (takamotoki) do angličtiny.

Použitie:  python 00_preklad_csv.py data/ data_en/
Každý súbor sa preloží samostatne (stĺpce + kategorické hodnoty).
Mená koní, džokejov, trénerov a majiteľov zostávajú po japonsky (sú to vlastné mená);
pre Umamusume kone je pridaný stĺpec horse_name_en.
"""
# 🎓 ===== NA UČENIE: čo robí tento skript =====
# 🎓 Toto nie je notebook, ale obyčajný Python skript – spúšťa sa celý naraz z
#    príkazového riadku (terminálu): python 00_preklad_csv.py ../data data_en
# 🎓 Text v trojitých úvodzovkách hore je „docstring“ – popis
#    súboru. Riadky začínajúce # sú komentáre (Python ich ignoruje).
# 🎓 Princíp prekladu: pre každý japonský stĺpec / hodnotu máme SLOVNÍK (dict) japonsky → anglicky a
#    pandas ho použije na celý stĺpec naraz (.rename pre názvy stĺpcov, .map pre hodnoty v stĺpci).
# 🎓 Skript dáta nečistí ani nemení – len prekladá. Čistenie je v notebookoch 01 a 02.
import os  # 🎓 práca so súbormi a priečinkami
import re  # 🎓 regulárne výrazy – hľadanie vzorov v texte (napr. „číslo + 万下“)
import sys  # 🎓 sys.argv = slová napísané za názvom skriptu pri spustení

import numpy as np  # 🎓 numpy – v tomto skripte sa napokon nepoužíva
import pandas as pd  # 🎓 pandas – tabuľky

# 🎓 sys.argv je zoznam: [názov skriptu, 1. argument, 2. argument, …]. Ak argument chýba, použije
#    sa predvolená hodnota. Zápis „A if podmienka else B“ = ak platí podmienka, vezmi A, inak B.
SRC = sys.argv[1] if len(sys.argv) > 1 else "data"
DST = sys.argv[2] if len(sys.argv) > 2 else "data_en"  # 🎓 2. argument = cieľový priečinok, inak „data_en“
os.makedirs(DST, exist_ok=True)  # 🎓 vytvor výstupný priečinok; exist_ok=True = ak už existuje, nevadí


def read(name):  # 🎓 funkcia: načítaj CSV zo zdrojového priečinka
    # 🎓 encoding="utf-8-sig" = kódovanie textu UTF-8 so značkou
    #    BOM na začiatku súboru (bežné pri CSV z Excelu/Windows)
    return pd.read_csv(os.path.join(SRC, name), encoding="utf-8-sig", low_memory=False)


def save(df, name):  # 🎓 funkcia: ulož tabuľku ako …_en.csv do cieľového priečinka
    path = os.path.join(DST, name.replace(".csv", "_en.csv"))  # 🎓 "x.csv" → "x_en.csv" v priečinku DST
    df.to_csv(path, index=False, encoding="utf-8")  # 🎓 index=False = neukladaj čísla riadkov ako stĺpec
    print(f"  -> {path}  {df.shape}")  # 🎓 výpis cesty a rozmerov uloženého súboru


# =====================================================================
# 1) RACE RESULT
# =====================================================================
RESULT_COLS = {  # 🎓 slovník: japonský názov stĺpca → anglický názov. Použije sa v .rename(columns=RESULT_COLS).
    "レース馬番ID": "race_horse_id",
    "レースID": "race_id",
    "レース日付": "date",
    "開催回数": "meeting_no",
    "競馬場コード": "track_code",
    "競馬場名": "track",
    "開催日数": "meeting_day",
    "競争条件": "race_class",
    "レース記号/[抽]": "sym_lottery_bracket",
    "レース記号/(馬齢)": "sym_weight_for_age",
    "レース記号/牝": "sym_fillies_mares_only",
    "レース記号/(父)": "sym_sire_restricted",
    "レース記号/(別定)": "sym_special_weight",
    "レース記号/(混)": "sym_mixed_foreign_bred",
    "レース記号/(ハンデ)": "sym_handicap",
    "レース記号/(抽)": "sym_lottery_bred",
    "レース記号/(市)": "sym_market_bred",
    "レース記号/(定量)": "sym_set_weight",
    "レース記号/牡": "sym_colts_only",
    "レース記号/関東配布馬": "sym_kanto_distributed",
    "レース記号/(指)": "sym_designated_jockey",
    "レース記号/関西配布馬": "sym_kansai_distributed",
    "レース記号/九州産馬": "sym_kyushu_bred",
    "レース記号/見習騎手": "sym_apprentice_jockey",
    "レース記号/せん": "sym_geldings",
    "レース記号/(国際)": "sym_international",
    "レース記号/[指]": "sym_designated_local",
    "レース記号/(特指)": "sym_special_designated",
    "レース番号": "race_no",
    "重賞回次": "graded_edition",
    "レース名": "race_name_jp",
    "リステッド・重賞競走": "grade",
    "障害区分": "jump",
    "芝・ダート区分": "surface",
    "芝・ダート区分2": "surface2",
    "右左回り・直線区分": "direction",
    "内・外・襷区分": "course_inner_outer",
    "距離(m)": "distance_m",
    "天候": "weather",
    "馬場状態1": "going",
    "馬場状態2": "going2",
    "発走時刻": "post_time",
    "着順": "place",
    "着順注記": "place_note",
    "枠番": "bracket",
    "馬番": "horse_no",
    "馬名": "horse_name",
    "性別": "sex",
    "馬齢": "age",
    "斤量": "weight_carried_kg",
    "騎手": "jockey",
    "タイム": "time",
    "着差": "margin",
    "1コーナー": "pos_corner1",
    "2コーナー": "pos_corner2",
    "3コーナー": "pos_corner3",
    "4コーナー": "pos_corner4",
    "上り": "last_3f_sec",
    "単勝": "win_odds",
    "人気": "popularity",
    "馬体重": "horse_weight_kg",
    "場体重増減": "horse_weight_change_kg",
    "東西・外国・地方区分": "stable_region",
    "調教師": "trainer",
    "馬主": "owner",
    "賞金(万円)": "prize_10k_yen",
}

# 🎓 slovníky pre HODNOTY v stĺpcoch (použijú sa cez .map). Hodnota, ktorá v slovníku nie je, sa zmení na NaN.
TRACK = {"東京": "Tokyo", "京都": "Kyoto", "中山": "Nakayama", "阪神": "Hanshin", "中京": "Chukyo",
         "新潟": "Niigata", "小倉": "Kokura", "福島": "Fukushima", "札幌": "Sapporo", "函館": "Hakodate"}
SURFACE = {"芝": "turf", "ダート": "dirt"}  # 🎓 povrch: tráva / piesok
GOING = {"良": "firm", "稍重": "good", "重": "yielding", "不良": "soft"}  # 🎓 stav dráhy
# 🎓 počasie
WEATHER = {"晴": "sunny", "曇": "cloudy", "雨": "rain", "小雨": "light_rain", "雪": "snow", "小雪": "light_snow"}
SEX = {"牡": "male", "牝": "female", "セ": "gelding"}  # 🎓 pohlavie
DIRECTION = {"右": "right", "左": "left", "直線": "straight"}  # 🎓 smer dráhy
COURSE = {"外": "outer", "内": "inner", "外-内": "outer-inner", "内-外": "inner-outer",  # 🎓 vnútorná / vonkajšia trať
          "内2周": "inner_2_laps", "外2周": "outer_2_laps", "襷": "diagonal"}
# 🎓 región stajne: východ, západ, lokálne dostihy, zahraničie
REGION = {"東": "east_miho", "西": "west_ritto", "地": "local_nar", "外": "foreign"}
# 🎓 trieda dostihu (G1, G2, G3, Listed…)
GRADE = {"G1": "G1", "G2": "G2", "G3": "G3", "L": "Listed", "G": "Graded",
         "J.G1": "J.G1", "J.G2": "J.G2", "J.G3": "J.G3"}
# 🎓 poznámky k umiestneniu (nedobehol, odstúpil…)
PLACE_NOTE = {"中": "did_not_finish", "取": "scratched", "除": "excluded",
              "降": "demoted", "失": "disqualified", "再": "rerun"}
# 🎓 odstupy: nos, hlava, krk, veľa dĺžok, mŕtvy dostih
MARGIN = {"ハナ": "nose", "アタマ": "head", "クビ": "neck", "大": "10+_lengths", "同着": "dead_heat"}

# race class: 3歳以上500万下 -> 3yo+ 5M_yen ; 2歳新馬 -> 2yo newcomer ...
# 🎓 zoznam dvojíc (japonsky, anglicky) – nahrádzajú sa postupne ako kúsky textu (nie celé hodnoty)
CLASS_WORDS = [("障害", "jump "), ("歳以上", "yo+ "), ("歳", "yo "), ("未勝利", "maiden"),
               ("新馬", "newcomer"), ("未出走", "unraced"), ("オープン", "open"),
               ("1勝クラス", "1_win_class"), ("2勝クラス", "2_win_class"), ("3勝クラス", "3_win_class")]


def translate_class(s):  # 🎓 funkcia: preklad triedy dostihu; s = jeden text
    if pd.isna(s):  # 🎓 prázdnu hodnotu necháme tak
        return s  # 🎓 …vráť ju bez zmeny
    # 🎓 regulárny výraz r"(\d+)万下": \d+ = jedna alebo viac číslic, zátvorky = „zapamätaj si
    #    túto časť“ (skupina 1). Každý výskyt nahradí funkcia lambda: m.group(1) = zapamätané
    #    číslo. "500万下" → 500 / 100 = 5 → "under_5M_yen" (:g = číslo bez zbytočných núl za
    #    desatinnou čiarkou). Predpona r"…" = „surový“ text, spätné lomky sa neprekladajú.
    s = re.sub(r"(\d+)万下", lambda m: f"under_{int(m.group(1)) / 100:g}M_yen", s)
    for jp, en in CLASS_WORDS:  # 🎓 postupne nahraď každé japonské slovo anglickým
        s = s.replace(jp, en)  # 🎓 nahraď japonské slovo anglickým
    # 🎓 \s+ = viac medzier za sebou → jedna medzera; strip = bez medzier na krajoch
    return re.sub(r"\s+", " ", s).strip()


def translate_margin(s):  # 🎓 funkcia: preklad odstupu za koňom pred ním
    if pd.isna(s):  # 🎓 prázdna hodnota?
        return s  # 🎓 …vráť ju bez zmeny
    for jp, en in MARGIN.items():  # 🎓 .items() = dvojice (kľúč, hodnota)
        s = s.replace(jp, en)  # 🎓 nahraď japonský výraz anglickým
    # 🎓 bodka v zlomku → medzera
    return s.replace(".", " ")   # "1.1/4" znamená 1 a 1/4 dĺžky -> "1 1/4"


# 🎓 slovník: japonský názov veľkého dostihu → anglický
RACE_NAMES = {  # hlavné dostihy
    "ジャパンカップ": "Japan Cup", "有馬記念": "Arima Kinen", "天皇賞(秋)": "Tenno Sho (Autumn)",
    "天皇賞(春)": "Tenno Sho (Spring)", "東京優駿": "Tokyo Yushun (Japanese Derby)", "皐月賞": "Satsuki Sho",
    "菊花賞": "Kikuka Sho", "宝塚記念": "Takarazuka Kinen", "桜花賞": "Oka Sho", "優駿牝馬": "Yushun Himba (Japanese Oaks)",
    "秋華賞": "Shuka Sho", "安田記念": "Yasuda Kinen", "大阪杯": "Osaka Hai", "スプリンターズS": "Sprinters Stakes",
    "マイルチャンピオンS": "Mile Championship", "エリザベス女王杯": "Queen Elizabeth II Cup",
    "高松宮記念": "Takamatsunomiya Kinen", "NHKマイルカップ": "NHK Mile Cup", "ヴィクトリアマイル": "Victoria Mile",
    "フェブラリーS": "February Stakes", "チャンピオンズカップ": "Champions Cup", "ジャパンカップダート": "Japan Cup Dirt",
    "阪神ジュベナイルF": "Hanshin Juvenile Fillies", "朝日フューチュリティ": "Asahi Hai Futurity Stakes",
    "ホープフルステークス": "Hopeful Stakes", "阪神3歳牝馬S": "Hanshin Sansai Himba Stakes",
    "朝日杯3歳ステークス": "Asahi Hai Sansai Stakes",
}

# 🎓 kľúč slovníka môže byť aj dvojica (tuple) – (meno, rok
#    narodenia), lebo mená sa opakujú (pozri notebook 02, horse_id)
UMA = {  # (japonské meno, rok narodenia) -> meno v Umamusume
    ("スペシャルウィーク", 1995): "Special Week", ("サイレンススズカ", 1994): "Silence Suzuka",
    ("トウカイテイオー", 1988): "Tokai Teio", ("メジロマックイーン", 1987): "Mejiro McQueen",
    ("オグリキャップ", 1985): "Oguri Cap", ("ゴールドシップ", 2009): "Gold Ship",
    ("キタサンブラック", 2012): "Kitasan Black", ("ナイスネイチャ", 1988): "Nice Nature",
    ("ライスシャワー", 1989): "Rice Shower", ("エルコンドルパサー", 1995): "El Condor Pasa",
    ("グラスワンダー", 1995): "Grass Wonder", ("ディープインパクト", 2002): "Deep Impact",
    ("アーモンドアイ", 2015): "Almond Eye", ("ツインターボ", 1988): "Twin Turbo",
    ("アグネスタキオン", 1998): "Agnes Tachyon", ("テイエムオペラオー", 1996): "T.M. Opera O",
    ("ナリタブライアン", 1991): "Narita Brian", ("ウオッカ", 2004): "Vodka",
    ("ダイワスカーレット", 2004): "Daiwa Scarlet", ("サトノダイヤモンド", 2013): "Satono Diamond",
    ("コントレイル", 2017): "Contrail", ("マヤノトップガン", 1992): "Mayano Top Gun",
    ("タマモクロス", 1984): "Tamamo Cross", ("エアグルーヴ", 1993): "Air Groove",
    ("セイウンスカイ", 1995): "Seiun Sky", ("キングヘイロー", 1995): "King Halo",
    ("ビワハヤヒデ", 1990): "Biwa Hayahide", ("ウイニングチケット", 1990): "Winning Ticket",
    ("マチカネフクキタル", 1994): "Matikanefukukitaru", ("ミホノブルボン", 1989): "Mihono Bourbon",
    ("ゴールドシチー", 1984): "Gold City", ("メジロライアン", 1987): "Mejiro Ryan",
    ("ダイタクヘリオス", 1987): "Daitaku Helios", ("イナリワン", 1984): "Inari One",
    ("スーパークリーク", 1985): "Super Creek", ("サクラバクシンオー", 1989): "Sakura Bakushin O",
    ("ヒシアマゾン", 1991): "Hishi Amazon", ("フジキセキ", 1992): "Fuji Kiseki",
    ("タイキシャトル", 1994): "Taiki Shuttle", ("メイショウドトウ", 1996): "Meisho Doto",
    ("アドマイヤベガ", 1996): "Admire Vega", ("ナリタトップロード", 1996): "Narita Top Road",
    ("マンハッタンカフェ", 1998): "Manhattan Cafe", ("ジャングルポケット", 1998): "Jungle Pocket",
    ("シンボリクリスエス", 1999): "Symboli Kris S", ("ゼンノロブロイ", 2000): "Zenno Rob Roy",
    ("サトノクラウン", 2012): "Satono Crown", ("ドゥラメンテ", 2012): "Duramente",
    ("オルフェーヴル", 2008): "Orfevre", ("ジェンティルドンナ", 2009): "Gentildonna",
    ("ヴィルシーナ", 2009): "Verxina", ("カレンチャン", 2007): "Curren Chan",
}


def translate_result():  # 🎓 funkcia: preklad hlavného súboru s výsledkami
    print("race_result ...")  # 🎓 výpis, čo sa práve robí
    df = read("19860105-20210731_race_result.csv").rename(columns=RESULT_COLS)  # 🎓 načítaj a premenuj stĺpce

    # 🎓 .map(slovník) nahradí každú hodnotu stĺpca jej prekladom zo slovníka
    df["track"] = df["track"].map(TRACK)
    df["surface"] = df["surface"].map(SURFACE)  # 🎓 povrch
    df["surface2"] = df["surface2"].map(SURFACE)  # 🎓 druhý povrch (v dátach je stĺpec prázdny)
    df["direction"] = df["direction"].map(DIRECTION)  # 🎓 smer dráhy
    df["course_inner_outer"] = df["course_inner_outer"].map(COURSE)  # 🎓 vnútorná / vonkajšia trať
    df["weather"] = df["weather"].str.strip().map(WEATHER)  # 🎓 str.strip() najprv odstráni medzery okolo textu
    df["going"] = df["going"].map(GOING)  # 🎓 stav dráhy
    df["going2"] = df["going2"].map(GOING)  # 🎓 druhý stav dráhy (v dátach prázdny)
    df["sex"] = df["sex"].map(SEX)  # 🎓 pohlavie
    df["stable_region"] = df["stable_region"].map(REGION)  # 🎓 región stajne
    df["grade"] = df["grade"].map(GRADE)  # 🎓 trieda dostihu
    df["place_note"] = df["place_note"].map(PLACE_NOTE)  # 🎓 poznámka k umiestneniu
    # 🎓 vyplnené = 1, prázdne = 0
    df["jump"] = df["jump"].notna().astype(int)              # 1 = prekážkový dostih
    # 🎓 .map(funkcia) zavolá funkciu na každú hodnotu stĺpca
    df["race_class"] = df["race_class"].map(translate_class)
    df["margin"] = df["margin"].map(translate_margin)  # 🎓 odstupy cez funkciu translate_margin

    # race symbols: text -> 0/1
    # 🎓 list comprehension: všetky stĺpce, ktorých názov začína "sym_"; vyplnené (notna) → 1, prázdne → 0
    for c in [c for c in df.columns if c.startswith("sym_")]:
        df[c] = df[c].notna().astype(int)  # 🎓 symbol je uvedený → 1, inak 0

    # race name: preklad hlavných dostihov; ak je názov len trieda dostihu, preloží sa ako trieda
    names = df["race_name_jp"]  # 🎓 japonské názvy dostihov
    en = names.map(RACE_NAMES)  # 🎓 hlavné dostihy → anglický názov, ostatné → NaN
    # 🎓 insert(pozícia, názov, hodnoty) vloží nový stĺpec hneď za race_name_jp. names.where(podmienka,
    #    iné): kde podmienka platí, nechá pôvodný názov, inde dá „iné“. Názvy so znakom 歳 (vek) sú len
    #    triedy dostihu → preložia sa ako trieda. fillna: tam, kde nie je preklad hlavného dostihu.
    df.insert(df.columns.get_loc("race_name_jp") + 1, "race_name_en",
              en.fillna(names.where(~names.str.contains(r"歳"), names.map(translate_class))))

    # vek: do roku 2000 sa v Japonsku vek počítal o 1 vyšší -> medzinárodný vek a rok narodenia
    year = df["date"].str[:4].astype(int)  # 🎓 prvé 4 znaky dátumu = rok
    age_intl = df["age"] - (year <= 2000).astype(int)  # 🎓 True/False → 1/0: do roku 2000 odčítaj 1
    df.insert(df.columns.get_loc("age") + 1, "age_international", age_intl)  # 🎓 nový stĺpec hneď za stĺpcom age
    # 🎓 rok narodenia = rok dostihu − vek
    df.insert(df.columns.get_loc("age") + 2, "birth_year", year - age_intl)
    # 🎓 UMA.get(kľúč) vráti Umamusume meno, alebo None, ak kôň v slovníku
    #    nie je. zip spáruje mená a roky narodenia riadok po riadku.
    df.insert(df.columns.get_loc("horse_name") + 1, "horse_name_en",
              [UMA.get((n, b)) for n, b in zip(df["horse_name"], df["birth_year"])])
    save(df, "19860105-20210731_race_result.csv")  # 🎓 ulož preložený súbor


# =====================================================================
# 2) ODDS / PAYOUTS
# =====================================================================
BET = {"単勝": "win", "複勝": "place", "枠連": "bracket_quinella", "馬連": "quinella",  # 🎓 slovník typov stávok
       "ワイド": "wide", "馬単": "exacta", "三連複": "trio", "三連単": "trifecta"}


def odds_col(c):  # 🎓 funkcia: preklad názvu jedného stĺpca súboru s kurzami
    if c == "レースID":  # 🎓 stĺpec s ID dostihu?
        return "race_id"  # 🎓 …má jednoduchý preklad
    # 🎓 regulárny výraz rozdelí názov stĺpca na 3 časti: (.+?) = typ stávky (čo najkratší text), (\d) = jedna
    #    číslica, _ = podčiarkovník, (.+) = zvyšok. Príklad: "単勝1_馬番" → "単勝", "1", "馬番" → "win1_horse_no".
    m = re.match(r"(.+?)(\d)_(.+)", c)
    # 🎓 3 časti z regulárneho výrazu: typ stávky (preložený cez BET), číslo, zvyšok
    bet, n, rest = BET[m.group(1)], m.group(2), m.group(3)
    # 🎓 preklad japonských slov vo zvyšku názvu (replace za sebou)
    rest = (rest.replace("馬番", "horse_no").replace("オッズ", "payout_yen")
                .replace("人気", "popularity").replace("組合せ", "combo_"))
    return f"{bet}{n}_{rest}"  # 🎓 nový názov, napr. win1_horse_no


def translate_odds():  # 🎓 funkcia: preklad súboru s kurzami a výplatami
    print("odds ...")  # 🎓 výpis, čo sa práve robí
    df = read("19860105-20210731_odds.csv")  # 🎓 načítanie
    df.columns = [odds_col(c) for c in df.columns]  # 🎓 nové názvy: funkcia odds_col pre každý pôvodný názov
    save(df, "19860105-20210731_odds.csv")  # 🎓 uloženie


# =====================================================================
# 3) LAP TIME
# =====================================================================
def translate_laptime():  # 🎓 funkcia: preklad súboru s časmi úsekov
    print("laptime ...")  # 🎓 výpis, čo sa práve robí
    df = read("19860105-20210731_laptime.csv")  # 🎓 načítanie
    # 🎓 základné premenovania; ostatné stĺpce doplní cyklus
    ren = {"レースID": "race_id", "前半3ハロン": "first_3f_sec", "上がり3ハロン": "last_3f_sec"}
    for c in df.columns:  # 🎓 stĺpce s časmi úsekov sa premenujú podľa vzoru, nie jeden po druhom
        if c.startswith("ラップタイム"):  # 🎓 stĺpce s časom jednotlivých úsekov…
            ren[c] = "lap_" + c.replace("ラップタイム", "") + "_sec"  # 🎓 …→ lap_<číslo>_sec
        elif c.startswith("ペース"):  # 🎓 stĺpce s priebežným časom…
            ren[c] = "cumulative_" + c.replace("ペース", "") + "_sec"  # 🎓 …→ cumulative_<číslo>_sec
    save(df.rename(columns=ren), "19860105-20210731_laptime.csv")  # 🎓 premenuj a ulož


# =====================================================================
# 4) CORNER PASSING ORDER
# =====================================================================
def translate_corner():  # 🎓 funkcia: preklad súboru s poradím v zákrutách
    print("corner_passing_order ...")  # 🎓 výpis, čo sa práve robí
    df = read("20020615-20210731_corner_passing_order.csv")  # 🎓 načítanie
    # 🎓 premenovanie 5 stĺpcov
    df = df.rename(columns={"レースID": "race_id", "1コーナー": "corner1", "2コーナー": "corner2",
                            "3コーナー": "corner3", "4コーナー": "corner4"})
    save(df, "20020615-20210731_corner_passing_order.csv")  # 🎓 uloženie


# 🎓 tento blok sa vykoná, len keď súbor spustíme priamo (python
#    00_preklad_csv.py), nie pri „import“ z iného súboru
if __name__ == "__main__":
    translate_odds()  # 🎓 1) kurzy
    translate_laptime()  # 🎓 2) časy úsekov
    translate_corner()  # 🎓 3) poradie v zákrutách
    translate_result()  # 🎓 4) výsledky (najväčší súbor, trvá najdlhšie)

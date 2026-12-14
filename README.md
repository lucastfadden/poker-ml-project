Python version: 3.14.6

# Poker Project: Predicting Who Wins a Contested Poker Hand

**Question:** When a player calls or raises before the flop, how likely are they to win the hand, using only what they know at that moment?

**Data:** the 10,000 Poker hands (Pluribus AI playing agaisnt poker professionals) (Brown & Sandholm, 2019), https://github.com/uoftcprg/phh-dataset, folder `data/pluribus`.

For the modelling, I use logistic regression and XGBoost. ROC, SHAP for evaluation + interpretation.

| Step | Description |
|---|---|
| 1 | Build the data, keep contested pots, charts, train/test split |
| 2 | Logistic regression, with and without the player's own action |
| 3 | XGBoost win/loss, tuned in four stages |
| 4 | XGBoost on big blinds won, the secondary target |
| 5 | Compare the models; SHAP importance and two single-hand examples |

First, I load every library the notebook needs (data handling, statsmodels and scikit-learn for logistic regression, XGBoost, SHAP, plotting), hide library warnings so the output stays clean, and set a plain white chart style.


```python
%pip install xgboost shap plotnine statsmodels scikit-learn
```

    Requirement already satisfied: xgboost in c:\Users\lucas\anaconda3\Lib\site-packages (3.4.1)
    Requirement already satisfied: shap in c:\Users\lucas\anaconda3\Lib\site-packages (0.54.1)
    Requirement already satisfied: plotnine in c:\Users\lucas\anaconda3\Lib\site-packages (0.15.9)
    Requirement already satisfied: statsmodels in c:\Users\lucas\anaconda3\Lib\site-packages (0.14.6)
    Requirement already satisfied: scikit-learn in c:\Users\lucas\anaconda3\Lib\site-packages (1.9.0)
    Requirement already satisfied: numpy in c:\Users\lucas\anaconda3\Lib\site-packages (from xgboost) (2.4.6)
    Requirement already satisfied: scipy in c:\Users\lucas\anaconda3\Lib\site-packages (from xgboost) (1.18.0)
    Requirement already satisfied: pandas in c:\Users\lucas\anaconda3\Lib\site-packages (from shap) (3.0.3)
    Requirement already satisfied: tqdm>=4.27.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from shap) (4.68.2)
    Requirement already satisfied: packaging>20.9 in c:\Users\lucas\anaconda3\Lib\site-packages (from shap) (26.0)
    Requirement already satisfied: slicer==0.0.8 in c:\Users\lucas\anaconda3\Lib\site-packages (from shap) (0.0.8)
    Requirement already satisfied: cloudpickle in c:\Users\lucas\anaconda3\Lib\site-packages (from shap) (3.1.2)
    Requirement already satisfied: matplotlib>=3.8.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from plotnine) (3.11.0)
    Requirement already satisfied: mizani~=0.14.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from plotnine) (0.14.6)
    Requirement already satisfied: tzdata in c:\Users\lucas\anaconda3\Lib\site-packages (from mizani~=0.14.0->plotnine) (2026.2)
    Requirement already satisfied: patsy>=0.5.6 in c:\Users\lucas\anaconda3\Lib\site-packages (from statsmodels) (1.0.2)
    Requirement already satisfied: joblib>=1.4.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from scikit-learn) (1.5.3)
    Requirement already satisfied: narwhals>=2.0.1 in c:\Users\lucas\anaconda3\Lib\site-packages (from scikit-learn) (2.23.0)
    Requirement already satisfied: threadpoolctl>=3.5.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from scikit-learn) (3.5.0)
    Requirement already satisfied: contourpy>=1.0.1 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (1.3.3)
    Requirement already satisfied: cycler>=0.10 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (0.12.1)
    Requirement already satisfied: fonttools>=4.22.0 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (4.63.0)
    Requirement already satisfied: kiwisolver>=1.3.1 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (1.4.9)
    Requirement already satisfied: pillow>=9 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (12.3.0)
    Requirement already satisfied: pyparsing>=3 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (3.2.5)
    Requirement already satisfied: python-dateutil>=2.7 in c:\Users\lucas\anaconda3\Lib\site-packages (from matplotlib>=3.8.0->plotnine) (2.9.0.post0)
    Requirement already satisfied: six>=1.5 in c:\Users\lucas\anaconda3\Lib\site-packages (from python-dateutil>=2.7->matplotlib>=3.8.0->plotnine) (1.17.0)
    Requirement already satisfied: colorama in c:\Users\lucas\anaconda3\Lib\site-packages (from tqdm>=4.27.0->shap) (0.4.6)
    Note: you may need to restart the kernel to use updated packages.
    


```python
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*penalty.*")
warnings.filterwarnings("ignore", message="IProgress not found")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
import statsmodels.api as sm
import xgboost as xgb
import shap
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, roc_auc_score, roc_curve, log_loss, confusion_matrix,
                             ConfusionMatrixDisplay, mean_squared_error, mean_absolute_error)
from plotnine import ggplot, aes, geom_line, geom_abline, coord_equal, labs, theme, theme_bw, element_blank, element_text, guides, guide_legend

plain = theme_bw() + theme(panel_grid_major=element_blank(), panel_grid_minor=element_blank(),
                           panel_border=element_blank(), panel_background=element_blank())
```

# Step 1: Building + Checking the Data

Starting with the Github data (10,000 poker hand files), I create one modelling table. I remove the pots only one player entered, show the data visually in three charts, and split the hands into training and test sets. Every later step starts from `train` and `test`.

## 1a. Parse Through and Fix the Hand Files

I change the hand files to keep one row per player per hand, with only players who called or raised before the flop. I also add `hand_id`, `n_entered`, `contested` and `won_bb`. Finally. I show summary statistics and charts that use contested pots only.


```python
import sys
import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RANKS = "23456789TJQKA" # Turns a card rank into a number
POSITIONS = {1: "SB", 2: "BB", 3: "UTG", 4: "MP", 5: "CO", 6: "BTN"} # Creates seat number
POS_ORDER = ["UTG", "MP", "CO", "BTN", "SB", "BB"] # Creates the order of actions


def card_features(cards: str) -> dict: # Defining a funtion "card_feautures" which takes the input "cards" and gives back a dictionary
    r1, s1, r2, s2 = cards[0], cards[1], cards[2], cards[3] # Splits the "cards" text data (ex. 6s8h) into four pieces, collecting both card's rank and suit
    if RANKS.index(r2) > RANKS.index(r1):
        r1, s1, r2, s2 = r2, s2, r1, s1 # Looks up both ranks in RANKS. If the second card is higher, it swaps the two cards. Allows the model to treat all hands the same.
    hi, lo = RANKS.index(r1) + 2, RANKS.index(r2) + 2   # Makes the numbers match the card values. Hi = higher card's value; lo = lower card's value
    pair, suited = r1 == r2, s1 == s2 # Yes/No if a hand is a pair or suited
    hand_class = r1 + r2 if pair else r1 + r2 + ("s" if suited else "o") # Builds the standard name of a hand (ex. 86o)
    return {"hand_class": hand_class, "high_rank": hi, "low_rank": lo,
            "pair": int(pair), "suited": int(suited), "gap": hi - lo}


def parse_hand(path: Path) -> list[dict]: # Creates function that takes one hand file and turns it into six rows
    with open(path, "rb") as f:
        h = tomllib.load(f)

    blinds = h["blinds_or_straddles"] # Gets each seat's blind
    put_in = {i + 1: blinds[i] for i in range(len(blinds))}   # Chips each seat has put in so far
    current_bet = max(blinds) # The amount everyone must match to stay in.
    hole, first = {}, {} # Two empty dictionaries: hole for each seat's cards, first for each seat's first decision.
    raises, callers = 0, 0 # Counters for raises and calls so far

    for a in h["actions"]: # Loops through the actions in order. a is one action
        p = a.split() # Splits the action on its spaces: "d dh p1 6s8h" becomes ['d', 'dh', 'p1', '6s8h'] "p3 f" becomes ['p3', 'f']
        if p[0] == "d" and p[1] == "dh": # The dealer deals hole cards
            hole[int(p[2][1:])] = p[3]
            continue
        if p[0] == "d" and p[1] == "db": # The flop has arrived
            break
        if not p[0].startswith("p"):  # Skips any other line that isn't a player action
            continue
        seat, verb = int(p[0][1:]), p[1]
        if seat not in first:   # The first time a seat acts, it takes a snapshot of the situation and stores it in first
            first[seat] = {
                "first_action": {"f": "fold", "cc": "call", "cbr": "raise"}.get(verb, verb), # Turns the code into a word: f → "fold", cc → "call", cbr → "raise".
                "raise_to": int(p[2]) if verb == "cbr" else np.nan, # The raise amount if they raised
                "facing_bet": current_bet, # The bet they had to match at that moment.
                "to_call": current_bet - put_in[seat], # How many more chips they needed: the bet minus what they'd already put in.
                "raises_before": raises, # Raises before they acted
                "callers_before": callers, # Calls (since the last raise) before they acted.
            }
        if verb == "cbr":  # After recording the snapshot, this updates the "scoreboard" so that each situation a player is facing is up to date.
            current_bet = int(p[2]); put_in[seat] = current_bet; raises += 1; callers = 0
        elif verb == "cc":
            put_in[seat] = current_bet; callers += 1

    
    # Now, build one row per player with descriptive columns
    rows = [] # An empty list to fill with rows
    for seat, cards in hole.items(): # Loops over the six seats and their cards.
        info = first.get(seat, {"first_action": "none"}) # Gets that seat's snapshot
        won_chips = h["finishing_stacks"][seat - 1] - h["starting_stacks"][seat - 1] # Chips won or lost in the hand
        rows.append({
            "session": path.parent.name, "hand": h.get("hand"), # Which hand this is
            "player": h["players"][seat - 1], # The player's name, and 1 if it's the AI.
            "is_pluribus": int(h["players"][seat - 1] == "Pluribus"),
            "seat": seat, "position": POSITIONS[seat], "cards": cards, 
            **card_features(cards), **info, # Runs the card_feautures that I created
            "saw_flop": int(any(x.startswith("d db") for x in h["actions"])),  # 1 if any action starts with "d db" (a flop was dealt)
            "won_chips": won_chips, "won": int(won_chips > 0), # 1 if won_chips is above 0, otherwise 0.
        })
    return rows

# Main() finds all 10,000 hand files, runs parse_hand() on each one, combines the results into one table, 
# builds the modelling table and adds the extra columns, and prints summary statistics and saves three charts.
def main(folder: str) -> None:
    files = sorted(Path(folder).rglob("*.phh"))
    print(f"Hand files found: {len(files):,}")
    df = pd.DataFrame([r for f in files for r in parse_hand(f)])
    df.to_csv("poker_all_players.csv", index=False)

    m = df[df["first_action"].isin(["call", "raise"])].copy()

 
    m["hand_id"] = m["session"] + "_" + m["hand"].astype(str)          # A unique name for each hand: session + hand number
    m["n_entered"] = m.groupby("hand_id")["player"].transform("size")  # How many players called or raised in that hand
    m["contested"] = (m["n_entered"] > 1).astype(int)                  # 1 if 2+ players entered, 0 if only one did
    m["won_bb"] = m["won_chips"] / 100                                 # Chips won divided by 100, which is big blinds won

    m.to_csv("poker_model_data.csv", index=False)

    # Summary statistics 
    print(f"All player-hands: {len(df):,} | modelling rows: {len(m):,} "
          f"from {m.groupby(['session', 'hand']).ngroups:,} hands")
    def show(title, value):
        print()
        print(title)
        print(value)

    show("First action (all players):", df["first_action"].value_counts())

    # How many players enter each hand, and how often each group wins.
    show("Hands by number of players entering:",
         m.groupby("hand_id")["n_entered"].first().value_counts().sort_index())
    show("Win rate by number of players entering:",
         m.groupby("n_entered")["won"].agg(["mean", "size"]).round(3))

    #This code removes the hands where only one player entered, then prints a line confirming how many rows are left.
    c = m[m["contested"] == 1].copy()
    print()
    print(f"Contested rows kept: {len(c):,} of {len(m):,} "
          f"({len(m) - len(c):,} single-entrant rows removed), from {c['hand_id'].nunique():,} hands")

    
    # Summary statistics for contested pots
    rate = lambda col: c.groupby(col)["won"].agg(["mean", "size"]).round(3)
    show("Win rate (contested rows):", round(c["won"].mean(), 3))
    show("Win rate by action:", rate("first_action"))
    show("Win rate by position:", rate("position").reindex(POS_ORDER))
    show("Win rate, pocket pair vs not:", rate("pair"))
    show("Win rate, suited vs offsuit:", rate("suited"))
    show("Win rate, Pluribus vs humans:", rate("is_pluribus"))
    show("Win rate, hand ended before vs after the flop:", rate("saw_flop"))
    show("Share of rows facing a raise:", round((c["raises_before"] > 0).mean(), 3))
    show("Big blinds won (contested rows):", c["won_bb"].describe().round(2))
    show("Raise size (raise_to) for raises:", c["raise_to"].describe().round(1))
    counts = c["hand_class"].value_counts()
    show("Rows per starting hand:", counts.describe().round(1))
    show("Starting hands with fewer than 30 rows:", int((counts < 30).sum()))

    # Charts
    t = c.groupby(["position", "first_action"])["won"].mean().unstack().reindex(POS_ORDER)
    ax = t.plot.bar(figsize=(7, 4), rot=0)
    ax.axhline(c["won"].mean(), ls="--", c="grey", lw=1)
    ax.set_ylabel("Share of hands won"); ax.set_title("Win rate by position and action (contested pots)")
    plt.tight_layout(); plt.savefig("fig_winrate_position_action.png", dpi=150); plt.close()

    grid = np.full((13, 13), np.nan)
    rates = c.groupby("hand_class")["won"].mean()
    order = RANKS[::-1]
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            hc = a + b if i == j else (a + b + "s" if i < j else b + a + "o")
            grid[i, j] = rates.get(hc, np.nan)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(grid, cmap="RdYlGn", vmin=0.2, vmax=0.9)
    ax.set_xticks(range(13), order); ax.set_yticks(range(13), order)
    ax.set_title("Win rate by starting hand, contested pots (suited above diagonal)")
    fig.colorbar(im, label="Share of hands won")
    plt.tight_layout(); plt.savefig("fig_winrate_by_hand.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(c["won_bb"].clip(-30, 30), bins=np.arange(-30.5, 31, 1))
    plt.xlabel("Big blinds won in the hand (clipped at ±30)"); plt.ylabel("Player-hands")
    plt.title("Distribution of big blinds won (contested pots)")
    plt.tight_layout(); plt.savefig("fig_chips_won.png", dpi=150); plt.close()
    print()
    print("Saved: poker_all_players.csv, poker_model_data.csv, fig_*.png")

```


```python
# Run the script 
data_folder = "C:/Users/lucas/phh-dataset/data/pluribus"
main(data_folder)
```

    Hand files found: 10,000
    All player-hands: 60,000 | modelling rows: 16,195 from 8,942 hands
    
    First action (all players):
    first_action
    fold     42747
    raise    10510
    call      5685
    none      1058
    Name: count, dtype: int64
    
    Hands by number of players entering:
    n_entered
    1    2522
    2    5639
    3     729
    4      52
    Name: count, dtype: int64
    
    Win rate by number of players entering:
                mean   size
    n_entered              
    1          1.000   2522
    2          0.502  11278
    3          0.340   2187
    4          0.255    208
    
    Contested rows kept: 13,673 of 16,195 (2,522 single-entrant rows removed), from 6,420 hands
    
    Win rate (contested rows):
    0.472
    
    Win rate by action:
                   mean  size
    first_action             
    call          0.374  5685
    raise         0.542  7988
    
    Win rate by position:
               mean  size
    position             
    UTG       0.467  1201
    MP        0.472  1408
    CO        0.495  1810
    BTN       0.489  2214
    SB        0.508  2486
    BB        0.436  4554
    
    Win rate, pocket pair vs not:
           mean   size
    pair              
    0     0.456  11156
    1     0.544   2517
    
    Win rate, suited vs offsuit:
             mean  size
    suited             
    0       0.472  8109
    1       0.471  5564
    
    Win rate, Pluribus vs humans:
                  mean   size
    is_pluribus              
    0            0.470  11405
    1            0.483   2268
    
    Win rate, hand ended before vs after the flop:
               mean   size
    saw_flop              
    0         0.474   2282
    1         0.472  11391
    
    Share of rows facing a raise:
    0.479
    
    Big blinds won (contested rows):
    count    13673.00
    mean         0.28
    std         18.93
    min       -100.00
    25%         -3.00
    50%         -1.00
    75%          3.75
    max        202.00
    Name: won_bb, dtype: float64
    
    Raise size (raise_to) for raises:
    count     7988.0
    mean       420.9
    std        391.7
    min        200.0
    25%        225.0
    50%        225.0
    75%        400.0
    max      10000.0
    Name: raise_to, dtype: float64
    
    Rows per starting hand:
    count    169.0
    mean      80.9
    std       78.8
    min        4.0
    25%       23.0
    50%       52.0
    75%      122.0
    max      425.0
    Name: count, dtype: float64
    
    Starting hands with fewer than 30 rows:
    54
    
    Saved: poker_all_players.csv, poker_model_data.csv, fig_*.png
    

2,522 of the 16,195 rows are hands where only one player entered. I remove these rows, leaving 13,673 rows from 6,420 contested hands. The win rate in contested pots is 47.2%, so the no-skill baseline becomes always predict lose (52.8%). More specifically, contested hands that end before the flop win 47.4%, and hands that see a flop win 47.2%.

## 1b. The Charts


```python
display(Image("fig_winrate_position_action.png"))
```


    
![png](README_files/README_9_0.png)
    


As seen by the chart above, every position a raise wins more often than a call. The gap is largest in the blinds: a big-blind raise (a re-raise) wins 75%, a big-blind call 36%. Calling first to act (UTG) is the worst spot at 22%. This is why Step 2 compares models with and without the player's own action (feedback point 2).


```python
display(Image("fig_winrate_by_hand.png"))
```


    
![png](README_files/README_11_0.png)
    


Strong hands sit top-left (AA wins 88%, KK 85%, AKs 76%). Weak offsuit hands, bottom-right, look noisy because they are rarely played.


```python
display(Image("fig_chips_won.png"))
```


    
![png](README_files/README_13_0.png)
    


Most hands are won or lost by a few big blinds, but the tails run from -100 to +202. That makes big blinds won much noisier than win/loss, so it is the secondary target.

## 1c. Keep Contested Pots and Split by Hand

`contested` only chooses the rows. It's not a model input because a player can't know who will enter after them. The 80/20 split is by hand, so all players from one hand land on the same side.


```python
model_data = pd.read_csv("poker_model_data.csv")
data = model_data[model_data["contested"] == 1].reset_index(drop=True) # Keep the contested pots
split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=123)   
train_idx, test_idx = next(split.split(data, groups=data["hand_id"])) # Splits the data
train = data.iloc[train_idx].reset_index(drop=True) # Builds the tables, resetting the index
test = data.iloc[test_idx].reset_index(drop=True)
```


```python
print(train.shape, test.shape)                                    # check: about 80/20 of 13,673 rows
print(len(set(train["hand_id"]) & set(test["hand_id"])))          # check: expect 0, no hand on both sides
print(round(train["won"].mean(), 3), round(test["won"].mean(), 3)) # check: similar win rates
```

    (10939, 26) (2734, 26)
    0
    0.472 0.473
    

# Step 2: logistic regression (Module 4)

This step fits two logistic regressions: one on the situation only (cards, position, what earlier players did) and one that also adds the player's own action (call or raise, and raise size). First, I compare the two by AIC, then fit the lasso with the penalty chosen by cross-validated AUC, and finally score both on the test set.

## 2a. Features



```python
# This code builds the model inputs: it picks the columns the models are allowed to use and turns them all into numbers. 
# It also defines the two feature sets: situation and action.

POS_ORDER = ["UTG", "MP", "CO", "BTN", "SB", "BB"]

def make_features(df):
    pos = pd.get_dummies(pd.Categorical(df["position"], categories=POS_ORDER),  # turn position into numbers, makes one 0/1 column per position
                         prefix="pos", drop_first=True).astype(int).set_index(df.index)   
    # build the input table
    return pd.concat([
        df[["high_rank", "gap", "pair", "suited", "raises_before", "callers_before"]],
        (df["to_call"] / 100).rename("to_call_bb"),               
        pos,
        (df["first_action"] == "raise").astype(int).rename("raised"),   
        (df["raise_to"].fillna(0) / 100).rename("raise_to_bb"),  
    ], axis=1)

X_train, X_test = make_features(train), make_features(test)
y_train, y_test = train["won"], test["won"]

# The two feature sets
feature_sets = {
    "situation": [c for c in X_train.columns if c not in ("raised", "raise_to_bb")],
    "situation + own action": list(X_train.columns),
}
print({k: len(v) for k, v in feature_sets.items()}) 
X_train.head()
```

    {'situation': 12, 'situation + own action': 14}
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>high_rank</th>
      <th>gap</th>
      <th>pair</th>
      <th>suited</th>
      <th>raises_before</th>
      <th>callers_before</th>
      <th>to_call_bb</th>
      <th>pos_MP</th>
      <th>pos_CO</th>
      <th>pos_BTN</th>
      <th>pos_SB</th>
      <th>pos_BB</th>
      <th>raised</th>
      <th>raise_to_bb</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>12</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.6</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>14</td>
      <td>10</td>
      <td>0</td>
      <td>1</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>9</td>
      <td>3</td>
      <td>0</td>
      <td>1</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.1</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>13</td>
      <td>2</td>
      <td>0</td>
      <td>0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>2.1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>13</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.5</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>



## 2b. Compare the Two Models by AIC


```python
logit_fits = {} # empty containers
records = []
for name, cols in feature_sets.items(): 
    X = sm.add_constant(X_train[cols])    # adds intercept                 
    fit = sm.Logit(y_train, X).fit(disp=False)  # fits logistic regression
    logit_fits[name] = fit
    records.append({"model": name, "n_features": len(cols), "aic": fit.aic})
aic_table = pd.DataFrame(records)
aic_table.round(1)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>n_features</th>
      <th>aic</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>situation</td>
      <td>12</td>
      <td>14691.9</td>
    </tr>
    <tr>
      <th>1</th>
      <td>situation + own action</td>
      <td>14</td>
      <td>14363.1</td>
    </tr>
  </tbody>
</table>
</div>




```python
logit_fits["situation + own action"].summary2()   # prints results table
```




<table class="simpletable">
<tr>
        <td>Model:</td>              <td>Logit</td>           <td>Method:</td>          <td>MLE</td>    
</tr>
<tr>
  <td>Dependent Variable:</td>        <td>won</td>       <td>Pseudo R-squared:</td>    <td>0.053</td>   
</tr>
<tr>
         <td>Date:</td>        <td>2026-12-01 22:27</td>       <td>AIC:</td>        <td>14363.1016</td> 
</tr>
<tr>
   <td>No. Observations:</td>        <td>10939</td>            <td>BIC:</td>        <td>14472.6030</td> 
</tr>
<tr>
       <td>Df Model:</td>             <td>14</td>         <td>Log-Likelihood:</td>    <td>-7166.6</td>  
</tr>
<tr>
     <td>Df Residuals:</td>          <td>10924</td>          <td>LL-Null:</td>        <td>-7564.7</td>  
</tr>
<tr>
      <td>Converged:</td>           <td>1.0000</td>        <td>LLR p-value:</td>    <td>6.8431e-161</td>
</tr>
<tr>
    <td>No. Iterations:</td>        <td>6.0000</td>           <td>Scale:</td>         <td>1.0000</td>   
</tr>
</table>
<table class="simpletable">
<tr>
         <td></td>         <th>Coef.</th>  <th>Std.Err.</th>     <th>z</th>     <th>P>|z|</th> <th>[0.025</th>  <th>0.975]</th> 
</tr>
<tr>
  <th>const</th>          <td>-1.6022</td>  <td>0.1605</td>   <td>-9.9829</td> <td>0.0000</td> <td>-1.9168</td> <td>-1.2876</td>
</tr>
<tr>
  <th>high_rank</th>      <td>0.1017</td>   <td>0.0086</td>   <td>11.7694</td> <td>0.0000</td> <td>0.0848</td>  <td>0.1187</td> 
</tr>
<tr>
  <th>gap</th>            <td>-0.0937</td>  <td>0.0086</td>  <td>-10.8859</td> <td>0.0000</td> <td>-0.1106</td> <td>-0.0768</td>
</tr>
<tr>
  <th>pair</th>           <td>0.5181</td>   <td>0.0705</td>   <td>7.3498</td>  <td>0.0000</td> <td>0.3799</td>  <td>0.6562</td> 
</tr>
<tr>
  <th>suited</th>         <td>0.2809</td>   <td>0.0480</td>   <td>5.8487</td>  <td>0.0000</td> <td>0.1868</td>  <td>0.3751</td> 
</tr>
<tr>
  <th>raises_before</th>  <td>-0.3756</td>  <td>0.1035</td>   <td>-3.6302</td> <td>0.0003</td> <td>-0.5783</td> <td>-0.1728</td>
</tr>
<tr>
  <th>callers_before</th> <td>-0.2558</td>  <td>0.0738</td>   <td>-3.4653</td> <td>0.0005</td> <td>-0.4004</td> <td>-0.1111</td>
</tr>
<tr>
  <th>to_call_bb</th>     <td>-0.0448</td>  <td>0.0495</td>   <td>-0.9043</td> <td>0.3658</td> <td>-0.1418</td> <td>0.0523</td> 
</tr>
<tr>
  <th>pos_MP</th>         <td>0.0928</td>   <td>0.0900</td>   <td>1.0310</td>  <td>0.3026</td> <td>-0.0836</td> <td>0.2692</td> 
</tr>
<tr>
  <th>pos_CO</th>         <td>0.2379</td>   <td>0.0865</td>   <td>2.7496</td>  <td>0.0060</td> <td>0.0683</td>  <td>0.4075</td> 
</tr>
<tr>
  <th>pos_BTN</th>        <td>0.3534</td>   <td>0.0863</td>   <td>4.0951</td>  <td>0.0000</td> <td>0.1842</td>  <td>0.5225</td> 
</tr>
<tr>
  <th>pos_SB</th>         <td>0.3985</td>   <td>0.1006</td>   <td>3.9597</td>  <td>0.0001</td> <td>0.2012</td>  <td>0.5957</td> 
</tr>
<tr>
  <th>pos_BB</th>         <td>0.7214</td>   <td>0.1139</td>   <td>6.3352</td>  <td>0.0000</td> <td>0.4982</td>  <td>0.9446</td> 
</tr>
<tr>
  <th>raised</th>         <td>-0.0443</td>  <td>0.1191</td>   <td>-0.3725</td> <td>0.7095</td> <td>-0.2777</td> <td>0.1890</td> 
</tr>
<tr>
  <th>raise_to_bb</th>    <td>0.1316</td>   <td>0.0148</td>   <td>8.9189</td>  <td>0.0000</td> <td>0.1027</td>  <td>0.1605</td> 
</tr>
</table><br/>




Adding the player's own action lowers AIC from 14,692 to 14,363, a large improvement for two extra features. In the summary, **raise size** (`raise_to_bb`) is highly significant, while `raised` is not (p = 0.71): once raise size is known, the raise/call flag adds nothing. Cards, earlier raises and callers, and the later positions are all significant.

## 2c. Lasso With Cross-Validated Penalty 


```python
log10_lambdas = np.arange(2, -3 - 1e-12, -0.25)
lambda_seq = np.power(10.0, log10_lambdas)
C_seq = 1.0 / lambda_seq                          

n_folds = 10
score = "roc_auc"
cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=123)  # grouped by hand, so a hand's players share a fold
margin = 0

lasso = {}   # one entry per feature set: scaler, cv_table, chosen lambda, model, test probabilities
for name, cols in feature_sets.items():
    scaler = StandardScaler().fit(X_train[cols]) # fitted on training rows only
    x_train, x_test = scaler.transform(X_train[cols]), scaler.transform(X_test[cols])

    records = []
    for lam, C in zip(lambda_seq, C_seq):
        clf = LogisticRegression(penalty="l1", solver="saga", C=float(C), max_iter=5000, random_state=123)
        cv_scores = cross_val_score(clf, x_train, y_train, cv=cv, groups=train["hand_id"], scoring=score, n_jobs=-1)
        records.append({"lambda": lam, "C": C, "mean_auc": cv_scores.mean(),
                        "se_auc": cv_scores.std(ddof=1) / np.sqrt(n_folds)})
    cv_table = pd.DataFrame(records)

    best_idx = cv_table["mean_auc"].idxmax()
    threshold = cv_table.loc[best_idx, "mean_auc"] - margin * cv_table.loc[best_idx, "se_auc"]
    lambda_1se = cv_table.loc[cv_table["mean_auc"] >= threshold, "lambda"].max()

    final_clf = LogisticRegression(penalty="l1", solver="saga", C=1.0 / lambda_1se,
                                   max_iter=5000, random_state=123).fit(x_train, y_train)
    lasso[name] = {"cv_table": cv_table, "lambda": lambda_1se, "model": final_clf, "cols": cols,
                   "p_test": final_clf.predict_proba(x_test)[:, 1]}  # predict the test rows

for name, m in lasso.items():
    print(name, "| lambda:", round(m["lambda"], 4), "| best CV AUC:", round(m["cv_table"]["mean_auc"].max(), 4))
```

    situation | lambda: 1.0 | best CV AUC: 0.6059
    situation + own action | lambda: 10.0 | best CV AUC: 0.6413
    

Coefficients as Odds Ratios


```python
m = lasso["situation + own action"]
coefs = m["model"].coef_[0]
coef_table = pd.DataFrame({"feature": m["cols"], "coef": coefs, "odds_ratio_per_SD": np.exp(coefs)})
coef_table = coef_table.sort_values("coef", key=np.abs, ascending=False).reset_index(drop=True)
coef_table.round(3)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>feature</th>
      <th>coef</th>
      <th>odds_ratio_per_SD</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>raise_to_bb</td>
      <td>0.464</td>
      <td>1.590</td>
    </tr>
    <tr>
      <th>1</th>
      <td>high_rank</td>
      <td>0.293</td>
      <td>1.341</td>
    </tr>
    <tr>
      <th>2</th>
      <td>gap</td>
      <td>-0.270</td>
      <td>0.764</td>
    </tr>
    <tr>
      <th>3</th>
      <td>pos_BB</td>
      <td>0.259</td>
      <td>1.295</td>
    </tr>
    <tr>
      <th>4</th>
      <td>pair</td>
      <td>0.180</td>
      <td>1.197</td>
    </tr>
    <tr>
      <th>5</th>
      <td>raises_before</td>
      <td>-0.146</td>
      <td>0.865</td>
    </tr>
    <tr>
      <th>6</th>
      <td>suited</td>
      <td>0.119</td>
      <td>1.126</td>
    </tr>
    <tr>
      <th>7</th>
      <td>pos_SB</td>
      <td>0.108</td>
      <td>1.114</td>
    </tr>
    <tr>
      <th>8</th>
      <td>pos_BTN</td>
      <td>0.087</td>
      <td>1.091</td>
    </tr>
    <tr>
      <th>9</th>
      <td>callers_before</td>
      <td>-0.067</td>
      <td>0.935</td>
    </tr>
    <tr>
      <th>10</th>
      <td>to_call_bb</td>
      <td>-0.045</td>
      <td>0.956</td>
    </tr>
    <tr>
      <th>11</th>
      <td>pos_CO</td>
      <td>0.045</td>
      <td>1.046</td>
    </tr>
    <tr>
      <th>12</th>
      <td>pos_MP</td>
      <td>0.000</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>13</th>
      <td>raised</td>
      <td>0.000</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>



Reading the odds ratios. (per standard deviation, other features held fixed; position compared with UTG):
- Raise size is the strongest effect: 1.59.
- Cards: a higher top card (1.34), a pair (1.20) and suited cards (1.13) help; a wider gap between the cards hurts (0.76).
- Position: the big blind is best (1.30), followed by the small blind and button.
- Earlier action: earlier raises (0.87) and callers (0.94) lower the chance of winning, because there are more strong opponents.
- The lasso set `raised` and `pos_MP` to zero, matching their large p-values above.

## 2d. Test-set Results

The no-information rate is the accuracy of always predicting the larger class. With uncontested pots removed, that class is *lose*.


```python
base_rate = test["won"].value_counts(normalize=True).max()
threshold = 0.5

lr_results = []
for name, m in lasso.items():
    pred_cls = (m["p_test"] >= threshold).astype(int)
    lr_results.append({"model": f"Logistic: {name}", "auc": roc_auc_score(y_test, m["p_test"]),
                       "accuracy": accuracy_score(y_test, pred_cls), "log_loss": log_loss(y_test, m["p_test"])})
print("no-information rate:", round(base_rate, 4))
pd.DataFrame(lr_results).round(4)
```

    no-information rate: 0.5267
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>auc</th>
      <th>accuracy</th>
      <th>log_loss</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Logistic: situation</td>
      <td>0.6190</td>
      <td>0.5969</td>
      <td>0.6685</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Logistic: situation + own action</td>
      <td>0.6487</td>
      <td>0.6225</td>
      <td>0.6556</td>
    </tr>
  </tbody>
</table>
</div>



**Result**: The situation alone gives a test AUC of **0.619**. Adding the player's own action raises it to **0.649**, and accuracy rises from 59.7% to **62.3%**, against 52.7% for the no-information rate. How a player bets, especially how much they raise, carries real information about whether they will win.

# Step 3: XGBoost Win/Loss

This step fits a gradient-boosted tree model to the same features (situation + own action).


```python
dtrain = xgb.DMatrix(data=X_train, label=y_train)
dtest = xgb.DMatrix(data=X_test, label=y_test)

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=111111)
             .split(X_train, y_train, groups=train["hand_id"]))   # hand-grouped folds, passed to xgb.cv as folds=
rank_by = ["test_auc", "test_error"]
```

**Stage 1: `max_depth` and `min_child_weight` (Class 8, Step 11)**


```python
depths = [2, 3, 5]            # this data has a weak signal, so shallower trees
child_weights = [5, 7, 10]
base_params = {"objective": "binary:logistic", "eta": 0.10, "eval_metric": ["error", "auc"],
               "tree_method": "hist", "seed": 111111}
records = []
for md_ in depths:
    for mcw in child_weights:
        params_1 = dict(base_params, max_depth=md_, min_child_weight=mcw)
        cv_ = xgb.cv(params=params_1, dtrain=dtrain, num_boost_round=1000, folds=folds,   # folds= instead of nfold/stratified/shuffle
                     early_stopping_rounds=20, verbose_eval=False)
        best_row = cv_.iloc[len(cv_) - 1]   # the log stops at the best round
        records.append({"max_depth": md_, "min_child_weight": mcw, "best_round": len(cv_),
                        "test_error": float(best_row["test-error-mean"]), "test_auc": float(best_row["test-auc-mean"])})
cv_results_df = pd.DataFrame(records).sort_values(rank_by, ascending=[False, True]).reset_index(drop=True)
tuned_max_depth = int(cv_results_df.loc[0, "max_depth"])
tuned_min_child = int(cv_results_df.loc[0, "min_child_weight"])
cv_results_df.round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>max_depth</th>
      <th>min_child_weight</th>
      <th>best_round</th>
      <th>test_error</th>
      <th>test_auc</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>3</td>
      <td>5</td>
      <td>94</td>
      <td>0.3811</td>
      <td>0.6459</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>10</td>
      <td>109</td>
      <td>0.3815</td>
      <td>0.6458</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>7</td>
      <td>101</td>
      <td>0.3801</td>
      <td>0.6458</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2</td>
      <td>5</td>
      <td>60</td>
      <td>0.3817</td>
      <td>0.6452</td>
    </tr>
    <tr>
      <th>4</th>
      <td>3</td>
      <td>7</td>
      <td>77</td>
      <td>0.3800</td>
      <td>0.6452</td>
    </tr>
    <tr>
      <th>5</th>
      <td>3</td>
      <td>10</td>
      <td>75</td>
      <td>0.3802</td>
      <td>0.6449</td>
    </tr>
    <tr>
      <th>6</th>
      <td>5</td>
      <td>7</td>
      <td>51</td>
      <td>0.3837</td>
      <td>0.6431</td>
    </tr>
    <tr>
      <th>7</th>
      <td>5</td>
      <td>10</td>
      <td>50</td>
      <td>0.3850</td>
      <td>0.6428</td>
    </tr>
    <tr>
      <th>8</th>
      <td>5</td>
      <td>5</td>
      <td>51</td>
      <td>0.3857</td>
      <td>0.6420</td>
    </tr>
  </tbody>
</table>
</div>



Stage 2: `gamma` 


```python
gamma_vals = [0.00, 0.50, 1.00, 5.00, 10.00]
base_params = {"objective": "binary:logistic", "eta": 0.10, "max_depth": tuned_max_depth,
               "min_child_weight": tuned_min_child, "tree_method": "hist", "eval_metric": ["error", "auc"], "seed": 111111}
rows = []
for g in gamma_vals:
    params_2 = dict(base_params, gamma=float(g))
    cv_ = xgb.cv(params=params_2, dtrain=dtrain, num_boost_round=1000, folds=folds,   # 1000 rounds so early stopping decides
                 early_stopping_rounds=20, verbose_eval=False)
    best_row = cv_.iloc[len(cv_) - 1]
    rows.append({"gamma": g, "best_round": len(cv_),
                 "test_auc": float(best_row["test-auc-mean"]), "test_error": float(best_row["test-error-mean"])})
gamma_results = pd.DataFrame(rows).sort_values(rank_by, ascending=[False, True]).reset_index(drop=True)
tuned_gamma = float(gamma_results.loc[0, "gamma"])
gamma_results.round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>gamma</th>
      <th>best_round</th>
      <th>test_auc</th>
      <th>test_error</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.5</td>
      <td>84</td>
      <td>0.6461</td>
      <td>0.3802</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.0</td>
      <td>94</td>
      <td>0.6459</td>
      <td>0.3811</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1.0</td>
      <td>45</td>
      <td>0.6446</td>
      <td>0.3832</td>
    </tr>
    <tr>
      <th>3</th>
      <td>5.0</td>
      <td>27</td>
      <td>0.6422</td>
      <td>0.3860</td>
    </tr>
    <tr>
      <th>4</th>
      <td>10.0</td>
      <td>22</td>
      <td>0.6414</td>
      <td>0.3858</td>
    </tr>
  </tbody>
</table>
</div>



Stage 3: `subsample` and `colsample_bytree` 


```python
subsamples = [0.6, 0.8, 1.0]
colsamples = [0.6, 0.8, 1.0]
base_params = {"objective": "binary:logistic", "eta": 0.10, "max_depth": tuned_max_depth,
               "min_child_weight": tuned_min_child, "gamma": tuned_gamma,
               "tree_method": "hist", "eval_metric": ["error", "auc"], "seed": 111111}
rows = []
for cs in colsamples:
    for ss in subsamples:
        params_3 = dict(base_params, subsample=float(ss), colsample_bytree=float(cs))
        cv_ = xgb.cv(params=params_3, dtrain=dtrain, num_boost_round=1000, folds=folds,
                     early_stopping_rounds=20, verbose_eval=False)
        best_row = cv_.iloc[len(cv_) - 1]
        rows.append({"subsample": ss, "colsample_bytree": cs, "best_round": len(cv_),
                     "test_auc": float(best_row["test-auc-mean"]), "test_error": float(best_row["test-error-mean"])})
sc_results = pd.DataFrame(rows).sort_values(rank_by, ascending=[False, True]).reset_index(drop=True)
tuned_subsample = float(sc_results.loc[0, "subsample"])
tuned_colsample = float(sc_results.loc[0, "colsample_bytree"])
sc_results.head().round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>subsample</th>
      <th>colsample_bytree</th>
      <th>best_round</th>
      <th>test_auc</th>
      <th>test_error</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.8</td>
      <td>0.6</td>
      <td>102</td>
      <td>0.6466</td>
      <td>0.3804</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.6</td>
      <td>1.0</td>
      <td>62</td>
      <td>0.6465</td>
      <td>0.3816</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.8</td>
      <td>1.0</td>
      <td>86</td>
      <td>0.6465</td>
      <td>0.3817</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.8</td>
      <td>0.8</td>
      <td>50</td>
      <td>0.6462</td>
      <td>0.3775</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1.0</td>
      <td>1.0</td>
      <td>84</td>
      <td>0.6461</td>
      <td>0.3802</td>
    </tr>
  </tbody>
</table>
</div>



Stage 4: learning rate and number of trees


```python
etas = [0.3, 0.1, 0.05, 0.01]   # 0.005 dropped; it needs more than 1,000 trees
base_params = {"objective": "binary:logistic", "eval_metric": ["error", "auc"], "max_depth": tuned_max_depth,
               "min_child_weight": tuned_min_child, "gamma": tuned_gamma, "subsample": tuned_subsample,
               "colsample_bytree": tuned_colsample, "tree_method": "hist", "seed": 111111}
rows = []
for eta in etas:
    cv_ = xgb.cv(params=dict(base_params, eta=float(eta)), dtrain=dtrain, num_boost_round=1000, folds=folds,
                 early_stopping_rounds=100, verbose_eval=False)
    best_row = cv_.iloc[len(cv_) - 1]
    rows.append({"eta": eta, "best_round": len(cv_),
                 "test_auc": float(best_row["test-auc-mean"]), "test_error": float(best_row["test-error-mean"])})
summ_df = pd.DataFrame(rows).sort_values(rank_by, ascending=[False, True]).reset_index(drop=True)
tuned_eta = float(summ_df.loc[0, "eta"])
best_round = int(summ_df.loc[0, "best_round"])
summ_df.round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>eta</th>
      <th>best_round</th>
      <th>test_auc</th>
      <th>test_error</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.10</td>
      <td>102</td>
      <td>0.6466</td>
      <td>0.3804</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.05</td>
      <td>251</td>
      <td>0.6463</td>
      <td>0.3802</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.01</td>
      <td>1000</td>
      <td>0.6460</td>
      <td>0.3798</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0.30</td>
      <td>19</td>
      <td>0.6446</td>
      <td>0.3808</td>
    </tr>
  </tbody>
</table>
</div>



The tuned model, scored on the test set


```python
params_tuned = {
    "objective": "binary:logistic", "eval_metric": ["auc", "error"],
    "max_depth": tuned_max_depth, "min_child_weight": tuned_min_child, "gamma": tuned_gamma,
    "subsample": tuned_subsample, "colsample_bytree": tuned_colsample, "eta": tuned_eta,
    "tree_method": "hist", "seed": 111111,
}
xgb_tuned = xgb.train(params_tuned, dtrain, num_boost_round=best_round)

test_pred_tuned = xgb_tuned.predict(dtest)
test_pred_cls_t = (test_pred_tuned >= threshold).astype(int)
cm_t = confusion_matrix(y_test, test_pred_cls_t)
acc_t = accuracy_score(y_test, test_pred_cls_t)

print({k: params_tuned[k] for k in ["max_depth", "min_child_weight", "gamma", "subsample", "colsample_bytree", "eta"]}, "| trees:", best_round)
print("accuracy:", round(acc_t, 4), "| no-information rate:", round(base_rate, 4))
```

    {'max_depth': 3, 'min_child_weight': 5, 'gamma': 0.5, 'subsample': 0.8, 'colsample_bytree': 0.6, 'eta': 0.1} | trees: 102
    accuracy: 0.6152 | no-information rate: 0.5267
    


```python
disp = ConfusionMatrixDisplay(confusion_matrix=cm_t, display_labels=["Lost", "Won"])
disp.plot(cmap="Blues")
plt.title("Confusion Matrix: Tuned XGBoost")
plt.show()
```


    
![png](README_files/README_44_0.png)
    


Tuning picked shallow trees (depth 3), a little pruning (gamma 0.5), and 66 trees at learning rate 0.1. Every stage changed the cross-validated AUC by less than 0.005, so the model is not sensitive to these settings. Test accuracy is **62.2%** against a 52.7% no-information rate. The confusion matrix shows the model is cautious: at the 0.5 cut-off it catches 85% of the losses (1,218 of 1,440) but only 37% of the wins (483 of 1,294). It calls a hand a win only when the evidence is strong, such as a big raise with a strong hand.

# Step 4: XGBoost on Big Blinds Won


```python
dtrain_bb = xgb.DMatrix(data=X_train, label=train["won_bb"])
dtest_bb = xgb.DMatrix(data=X_test, label=test["won_bb"])

params_bb = dict(params_tuned, objective="reg:squarederror", eval_metric="rmse")   # regression instead of binary
cv_bb = xgb.cv(params=params_bb, dtrain=dtrain_bb, num_boost_round=1000, folds=folds,
               early_stopping_rounds=50, verbose_eval=False)
xgb_bb = xgb.train(params_bb, dtrain_bb, num_boost_round=len(cv_bb))
pred_bb = xgb_bb.predict(dtest_bb)

mean_bb = np.full(len(test), train["won_bb"].mean())   # baseline: the training mean
bb_results = pd.DataFrame([
    {"model": "Baseline (training mean)", "rmse": mean_squared_error(test["won_bb"], mean_bb) ** 0.5,
     "mae": mean_absolute_error(test["won_bb"], mean_bb)},
    {"model": "XGBoost", "rmse": mean_squared_error(test["won_bb"], pred_bb) ** 0.5,
     "mae": mean_absolute_error(test["won_bb"], pred_bb)},
])
print("trees:", len(cv_bb), "| correlation of prediction with result:", round(np.corrcoef(pred_bb, test["won_bb"])[0, 1], 3))
bb_results.round(3)
```

    trees: 27 | correlation of prediction with result: 0.101
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>rmse</th>
      <th>mae</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Baseline (training mean)</td>
      <td>20.533</td>
      <td>9.795</td>
    </tr>
    <tr>
      <th>1</th>
      <td>XGBoost</td>
      <td>20.431</td>
      <td>9.686</td>
    </tr>
  </tbody>
</table>
</div>



Big blinds won is almost unpredictable from pre-flop information. XGBoost lowers RMSE only from 20.53 to 20.46, the correlation between prediction and result is 0.10, and cross-validation kept just 8 trees. As the feedback expected, how much a player wins depends mostly on what happens after the flop, so win/loss is the more useful target.

# Step 5: Compare the Models and Explain the Best One

This step puts every win/loss model side by side on the test set, then uses SHAP values to show which factors drive the XGBoost predictions, overall and for two single hands.

## 5a. Results Table and ROC Curves


```python
results = pd.DataFrame([
    {"model": "No information (always lose)", "auc": 0.5, "accuracy": base_rate, "log_loss": log_loss(y_test, np.full(len(y_test), y_train.mean()))},
    *lr_results,
    {"model": "XGBoost (tuned)", "auc": roc_auc_score(y_test, test_pred_tuned), "accuracy": acc_t, "log_loss": log_loss(y_test, test_pred_tuned)},
])
results.round(4)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>model</th>
      <th>auc</th>
      <th>accuracy</th>
      <th>log_loss</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>No information (always lose)</td>
      <td>0.5000</td>
      <td>0.5267</td>
      <td>0.6917</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Logistic: situation</td>
      <td>0.6190</td>
      <td>0.5969</td>
      <td>0.6685</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Logistic: situation + own action</td>
      <td>0.6487</td>
      <td>0.6225</td>
      <td>0.6556</td>
    </tr>
    <tr>
      <th>3</th>
      <td>XGBoost (tuned)</td>
      <td>0.6589</td>
      <td>0.6152</td>
      <td>0.6494</td>
    </tr>
  </tbody>
</table>
</div>




```python
pred_dict = {"Logistic: situation": lasso["situation"]["p_test"],       
             "Logistic: + own action": lasso["situation + own action"]["p_test"],
             "XGBoost": test_pred_tuned}
curves, rows = [], []
for name, preds in pred_dict.items():
    fpr, tpr, cut = roc_curve(y_test, preds)
    auc_val = roc_auc_score(y_test, preds)
    curves.append(pd.DataFrame({"fpr": fpr, "tpr": tpr, "model": name}))
    rows.append({"model": name, "auc": auc_val})
df_curves = pd.concat(curves, ignore_index=True)
auc_table = pd.DataFrame(rows)
auc_table["label"] = auc_table["model"] + " (AUC=" + auc_table["auc"].round(3).astype(str) + ")"
df_curves["label"] = df_curves["model"].map(dict(zip(auc_table["model"], auc_table["label"])))

p_roc = (
    ggplot(df_curves, aes(x="fpr", y="tpr", color="label"))
    + geom_line(size=1.05, alpha=0.95)
    + geom_abline(intercept=0, slope=1, linetype="dashed", alpha=0.6)
    + coord_equal()
    + plain
    + theme(legend_position="bottom", legend_title=element_text(size=9), legend_text=element_text(size=9))
    + guides(color=guide_legend(ncol=1))   # one legend column so the labels fit
    + labs(title="ROC Curves on Test Set", x="False Positive Rate", y="True Positive Rate", color="")
)
p_roc
```




    
![png](README_files/README_51_0.png)
    



Every model beats the baseline, in the same order on AUC and log-loss: situation-only logistic (0.619) < logistic + own action (0.649) < XGBoost (0.657). 

## 5b. SHAP Values

SHAP splits each prediction into one push per feature (in log-odds), starting from the average prediction. Computed on the test rows.


```python
explainer = shap.TreeExplainer(xgb_tuned)
shap_values = explainer(X_test)   # test rows (Class 8 used training rows), so the examples below are unseen hands
shap.plots.bar(shap_values, max_display=14)
```


    
![png](README_files/README_54_0.png)
    



```python
shap.plots.beeswarm(shap_values, max_display=14)
```


    
![png](README_files/README_55_0.png)
    


**What drives the predictions.**
- **Raise size** matters most. Calls push the prediction down; big raises push it furthest up.
- **Cards** come next. A small `gap` (pairs and connected cards) and a high `high_rank` push towards winning.
- **The cost to call and earlier callers** push down: facing more chips and more opponents lowers the chance of winning.
- **Position** adds little once the betting is known, apart from the big blind.

The same ranking as the logistic regression: **own betting first, cards second, the action before you third, position last.**

## 5c. Two single hands (waterfall charts)


```python
hi, lo = int(np.argmax(test_pred_tuned)), int(np.argmin(test_pred_tuned))   # rows picked by prediction, not a fixed index
cols_show = ["player", "position", "cards", "first_action", "raise_to", "raises_before", "callers_before", "won", "won_bb"]
test.loc[[hi, lo], cols_show].assign(predicted_win=test_pred_tuned[[hi, lo]].round(3))
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>player</th>
      <th>position</th>
      <th>cards</th>
      <th>first_action</th>
      <th>raise_to</th>
      <th>raises_before</th>
      <th>callers_before</th>
      <th>won</th>
      <th>won_bb</th>
      <th>predicted_win</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>168</th>
      <td>MrPink</td>
      <td>BB</td>
      <td>AhAd</td>
      <td>raise</td>
      <td>1600.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1</td>
      <td>5.5</td>
      <td>0.936</td>
    </tr>
    <tr>
      <th>1096</th>
      <td>Bill</td>
      <td>BB</td>
      <td>Qh3h</td>
      <td>call</td>
      <td>NaN</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>0</td>
      <td>-48.0</td>
      <td>0.158</td>
    </tr>
  </tbody>
</table>
</div>




```python
shap.plots.waterfall(shap_values[hi], max_display=10)
```


    
![png](README_files/README_59_0.png)
    



```python
shap.plots.waterfall(shap_values[lo], max_display=10)
```


    
![png](README_files/README_60_0.png)
    


**Two single hands.**
- **Highest prediction, 89.8% (won 5.5 big blinds):** MrPink in the big blind with AA re-raises to 16 big blinds after one raise. The big raise (+1.10) and the pair of aces (`gap` 0: +0.65, `high_rank` 14: +0.45) push it up; facing 3 big blinds to call (-0.14) pulls slightly down.
- **Lowest prediction, 19.1% (lost 2.25 big blinds):** Eddie in the small blind just calls with 22 after a raise and one caller. The low card (-0.64), the caller before him (-0.37) and calling instead of raising (-0.33 together) push down; being a pair (`gap` 0, +0.24) is the only real push up.

# Summary

- **Data:** 13,673 player-hands from 6,420 contested pots. The 2,522 single-entrant rows (always won) were removed.
- **Own action matters:** Adding action (call/raise and raise size) raises test AUC from 0.619 to 0.649 and lowers AIC by 329.
- **Best model:** tuned XGBoost (AUC 0.657, accuracy 62.2%, against a 52.7% baseline). The logistic regression with own action is nearly as good (AUC 0.649) and easier to explain.
- **Big blinds won:** barely predictable (correlation 0.10), so win/loss is the better target.
- **Key factors (SHAP and odds ratios):** The biggest factors which contribute to win rate, in order, are: raise size, then card strength (gap, high card), action before you; then position.
- **Limits:** luck caps accuracy, because the board cards decide most hands. All players are elite, so the results describe strong play. 

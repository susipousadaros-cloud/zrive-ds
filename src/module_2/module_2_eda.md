```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
```


```python
import os
from pathlib import Path

print("CWD =", os.getcwd())

```

    CWD = /home/susip4/zrive-ds/src/module_2



```python
root = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path().resolve().parents[1]
DATA_DIR = root / "data"

df_orders    = pd.read_parquet(DATA_DIR / "orders.parquet")
df_regulars  = pd.read_parquet(DATA_DIR / "regulars.parquet")
df_abandoned = pd.read_parquet(DATA_DIR / "abandoned_carts.parquet")
df_inventory = pd.read_parquet(DATA_DIR / "inventory.parquet")
df_users     = pd.read_parquet(DATA_DIR / "users.parquet")
```


```python
pd.set_option('display.max_columns', None)
```

<h3>Understand all the df<h3>


```python
df_orders.head() #An order history of customers. Each row is an order and the item_ids for the order are stored as a list in the item_ids column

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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>ordered_items</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>10</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>2020-04-30 14:32:19</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618849693828, 33618860179588, 3361887404045...</td>
    </tr>
    <tr>
      <th>20</th>
      <td>2204707520644</td>
      <td>bf591c887c46d5d3513142b6a855dd7ffb9cc00697f6f5...</td>
      <td>2020-04-30 17:39:00</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618835243140, 33618835964036, 3361886244058...</td>
    </tr>
    <tr>
      <th>21</th>
      <td>2204838822020</td>
      <td>329f08c66abb51f8c0b8a9526670da2d94c0c6eef06700...</td>
      <td>2020-04-30 18:12:30</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618891145348, 33618893570180, 3361889766618...</td>
    </tr>
    <tr>
      <th>34</th>
      <td>2208967852164</td>
      <td>f6451fce7b1c58d0effbe37fcb4e67b718193562766470...</td>
      <td>2020-05-01 19:44:11</td>
      <td>2020-05-01</td>
      <td>1</td>
      <td>[33618830196868, 33618846580868, 3361891234624...</td>
    </tr>
    <tr>
      <th>49</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>2020-05-03 21:56:14</td>
      <td>2020-05-03</td>
      <td>1</td>
      <td>[33667166699652, 33667166699652, 3366717122163...</td>
    </tr>
  </tbody>
</table>
</div>




```python
print(df_orders['order_date'].isna().sum())
```

    0



```python
df_regulars.head() #Users are allowed to specify items that they wish to buy regularly. 
#This data gives the items each user has asked to get regularly, along with when they input that information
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
      <th>user_id</th>
      <th>variant_id</th>
      <th>created_at</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>3</th>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>33618848088196</td>
      <td>2020-04-30 15:07:03</td>
    </tr>
    <tr>
      <th>11</th>
      <td>aed88fc0b004270a62ff1fe4b94141f6b1db1496dbb0c0...</td>
      <td>33667178659972</td>
      <td>2020-05-05 23:34:35</td>
    </tr>
    <tr>
      <th>18</th>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>33619009208452</td>
      <td>2020-04-30 15:07:03</td>
    </tr>
    <tr>
      <th>46</th>
      <td>aed88fc0b004270a62ff1fe4b94141f6b1db1496dbb0c0...</td>
      <td>33667305373828</td>
      <td>2020-05-05 23:34:35</td>
    </tr>
    <tr>
      <th>47</th>
      <td>4594e99557113d5a1c5b59bf31b8704aafe5c7bd180b32...</td>
      <td>33667247341700</td>
      <td>2020-05-06 14:42:11</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_abandoned.head() #: If a user has added items to their basket but not bought them, we capture that information. 
#Items that were abandoned are stored as a list in item_ids.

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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>variant_id</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>[33826459287684, 33826457616516, 3366719212762...</td>
    </tr>
    <tr>
      <th>13</th>
      <td>20352449839236</td>
      <td>9d6187545c005d39e44d0456d87790db18611d7c7379bd...</td>
      <td>2021-06-27 05:24:13</td>
      <td>[34415988179076, 34037940158596, 3450282236326...</td>
    </tr>
    <tr>
      <th>45</th>
      <td>20478401413252</td>
      <td>e83fb0273d70c37a2968fee107113698fd4f389c442c0b...</td>
      <td>2021-07-18 08:23:49</td>
      <td>[34543001337988, 34037939372164, 3411360609088...</td>
    </tr>
    <tr>
      <th>50</th>
      <td>20481783103620</td>
      <td>10c42e10e530284b7c7c50f3a23a98726d5747b8128084...</td>
      <td>2021-07-18 21:29:36</td>
      <td>[33667268116612, 34037940224132, 3443605520397...</td>
    </tr>
    <tr>
      <th>52</th>
      <td>20485321687172</td>
      <td>d9989439524b3f6fc4f41686d043f315fb408b954d6153...</td>
      <td>2021-07-19 12:17:05</td>
      <td>[33667268083844, 34284950454404, 33973246886020]</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_users.head() # Information about users.
#customer_cohort_month refers to the specific month a group of customers first became active, such as making their first purchase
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
      <th>user_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2160</th>
      <td>0e823a42e107461379e5b5613b7aa00537a72e1b0eaa7a...</td>
      <td>Top Up</td>
      <td>UKH</td>
      <td>2021-05-08 13:33:49</td>
      <td>2021-05-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1123</th>
      <td>15768ced9bed648f745a7aa566a8895f7a73b9a47c1d4f...</td>
      <td>Top Up</td>
      <td>UKJ</td>
      <td>2021-11-17 16:30:20</td>
      <td>2021-11-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1958</th>
      <td>33e0cb6eacea0775e34adbaa2c1dec16b9d6484e6b9324...</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>2022-03-09 23:12:25</td>
      <td>2022-03-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>675</th>
      <td>57ca7591dc79825df0cecc4836a58e6062454555c86c35...</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>2021-04-23 16:29:02</td>
      <td>2021-04-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4694</th>
      <td>085d8e598139ce6fc9f75d9de97960fa9e1457b409ec00...</td>
      <td>Top Up</td>
      <td>UKJ</td>
      <td>2021-11-02 13:50:06</td>
      <td>2021-11-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_inventory.head() #Some information about each item_id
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
      <th>variant_id</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>tags</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>39587297165444</td>
      <td>3.09</td>
      <td>3.15</td>
      <td>heinz</td>
      <td>condiments-dressings</td>
      <td>[table-sauces, vegan]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>34370361229444</td>
      <td>4.99</td>
      <td>5.50</td>
      <td>whogivesacrap</td>
      <td>toilet-roll-kitchen-roll-tissue</td>
      <td>[b-corp, eco, toilet-rolls]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>34284951863428</td>
      <td>3.69</td>
      <td>3.99</td>
      <td>plenty</td>
      <td>toilet-roll-kitchen-roll-tissue</td>
      <td>[kitchen-roll]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>33667283583108</td>
      <td>1.79</td>
      <td>1.99</td>
      <td>thecheekypanda</td>
      <td>toilet-roll-kitchen-roll-tissue</td>
      <td>[b-corp, cruelty-free, eco, tissue, vegan]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>33803537973380</td>
      <td>1.99</td>
      <td>2.09</td>
      <td>colgate</td>
      <td>dental</td>
      <td>[dental-accessories]</td>
    </tr>
  </tbody>
</table>
</div>



<h3>DATA PREPARATION<h3>
<h2>merge orders and users df to see cutomers' info<h2>



```python
df_users_merged = df_orders.merge(df_users, on="user_id", how="inner")
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>ordered_items</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>2020-04-30 14:32:19</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618849693828, 33618860179588, 3361887404045...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>2020-04-30 14:32:19</td>
      <td>2020-04-01 00:00:00</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2204707520644</td>
      <td>bf591c887c46d5d3513142b6a855dd7ffb9cc00697f6f5...</td>
      <td>2020-04-30 17:39:00</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618835243140, 33618835964036, 3361886244058...</td>
      <td>Proposition</td>
      <td>UKM</td>
      <td>2020-04-30 17:39:00</td>
      <td>2020-04-01 00:00:00</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2204838822020</td>
      <td>329f08c66abb51f8c0b8a9526670da2d94c0c6eef06700...</td>
      <td>2020-04-30 18:12:30</td>
      <td>2020-04-30</td>
      <td>1</td>
      <td>[33618891145348, 33618893570180, 3361889766618...</td>
      <td>Top Up</td>
      <td>UKF</td>
      <td>2020-04-30 18:12:30</td>
      <td>2020-04-01 00:00:00</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2208967852164</td>
      <td>f6451fce7b1c58d0effbe37fcb4e67b718193562766470...</td>
      <td>2020-05-01 19:44:11</td>
      <td>2020-05-01</td>
      <td>1</td>
      <td>[33618830196868, 33618846580868, 3361891234624...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>2020-05-01 19:44:11</td>
      <td>2020-05-01 00:00:00</td>
      <td>4.0</td>
      <td>3.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>2020-05-03 21:56:14</td>
      <td>2020-05-03</td>
      <td>1</td>
      <td>[33667166699652, 33667166699652, 3366717122163...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>2020-05-03 21:56:14</td>
      <td>2020-05-01 00:00:00</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8768</th>
      <td>4026096910468</td>
      <td>f524eaf26b76bc6226747768f120ffcd23d5c3d52a0a19...</td>
      <td>2022-03-13 10:14:22</td>
      <td>2022-03-13</td>
      <td>5</td>
      <td>[33981947707524, 34284951273604, 3428495127360...</td>
      <td>Proposition</td>
      <td>UKK</td>
      <td>2021-04-21 18:53:58</td>
      <td>2021-04-01 00:00:00</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>8769</th>
      <td>4026464993412</td>
      <td>aa5e21db3186dcd84c161719c5ade8a19adb853ea8bfef...</td>
      <td>2022-03-13 18:30:31</td>
      <td>2022-03-13</td>
      <td>3</td>
      <td>[33803540725892, 34284950519940, 3437091504141...</td>
      <td>Proposition</td>
      <td>UKF</td>
      <td>2022-01-19 20:12:09</td>
      <td>2022-01-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8770</th>
      <td>4026553434244</td>
      <td>14be3833c19e0a1fd7e6db0e5375a3d1dcc9efafcb0e69...</td>
      <td>2022-03-13 20:11:50</td>
      <td>2022-03-13</td>
      <td>11</td>
      <td>[39283356663940, 39283356663940, 4015514504410...</td>
      <td>Top Up</td>
      <td>None</td>
      <td>2022-02-02 11:09:46</td>
      <td>2022-02-01 00:00:00</td>
      <td>6.0</td>
      <td>6.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>8771</th>
      <td>4026656030852</td>
      <td>500027bf392bfa9ef527919569fba44904d429155b7cf4...</td>
      <td>2022-03-13 22:29:24</td>
      <td>2022-03-13</td>
      <td>4</td>
      <td>[33824368033924, 33824368033924, 3382436803392...</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>2021-03-01 19:46:57</td>
      <td>2021-03-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>2022-03-14 00:24:59</td>
      <td>2022-03-14</td>
      <td>3</td>
      <td>[33826472558724, 34037939437700, 3428495186342...</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>2022-01-02 00:39:26</td>
      <td>2022-01-01 00:00:00</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>8773 rows × 15 columns</p>
</div>




```python
df_users_merged.shape
```




    (8773, 15)




```python
df_users_merged.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 8773 entries, 0 to 8772
    Data columns (total 15 columns):
     #   Column                 Non-Null Count  Dtype         
    ---  ------                 --------------  -----         
     0   id                     8773 non-null   int64         
     1   user_id                8773 non-null   object        
     2   created_at             8773 non-null   datetime64[us]
     3   order_date             8773 non-null   datetime64[us]
     4   user_order_seq         8773 non-null   int64         
     5   ordered_items          8773 non-null   object        
     6   user_segment           8773 non-null   object        
     7   user_nuts1             8699 non-null   object        
     8   first_ordered_at       8773 non-null   object        
     9   customer_cohort_month  8773 non-null   object        
     10  count_people           765 non-null    float64       
     11  count_adults           765 non-null    float64       
     12  count_children         765 non-null    float64       
     13  count_babies           765 non-null    float64       
     14  count_pets             765 non-null    float64       
    dtypes: datetime64[us](2), float64(5), int64(2), object(6)
    memory usage: 1.0+ MB



```python
#remove hour from data columns
df_users_merged["created_at"] = pd.to_datetime(df_users_merged["created_at"], errors="coerce").dt.strftime("%d/%m/%Y")
df_users_merged["order_date"] = pd.to_datetime(df_users_merged["order_date"], errors="coerce").dt.strftime("%d/%m/%Y")
df_users_merged["customer_cohort_month"] = pd.to_datetime(df_users_merged["customer_cohort_month"], errors="coerce").dt.strftime("%d/%m/%Y")
df_users_merged["first_ordered_at"] = pd.to_datetime(df_users_merged["first_ordered_at"], errors="coerce").dt.strftime("%d/%m/%Y")

```


```python
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>ordered_items</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>[33618849693828, 33618860179588, 3361887404045...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2204707520644</td>
      <td>bf591c887c46d5d3513142b6a855dd7ffb9cc00697f6f5...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>[33618835243140, 33618835964036, 3361886244058...</td>
      <td>Proposition</td>
      <td>UKM</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2204838822020</td>
      <td>329f08c66abb51f8c0b8a9526670da2d94c0c6eef06700...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>[33618891145348, 33618893570180, 3361889766618...</td>
      <td>Top Up</td>
      <td>UKF</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2208967852164</td>
      <td>f6451fce7b1c58d0effbe37fcb4e67b718193562766470...</td>
      <td>01/05/2020</td>
      <td>01/05/2020</td>
      <td>1</td>
      <td>[33618830196868, 33618846580868, 3361891234624...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>01/05/2020</td>
      <td>01/05/2020</td>
      <td>4.0</td>
      <td>3.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>03/05/2020</td>
      <td>03/05/2020</td>
      <td>1</td>
      <td>[33667166699652, 33667166699652, 3366717122163...</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>03/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8768</th>
      <td>4026096910468</td>
      <td>f524eaf26b76bc6226747768f120ffcd23d5c3d52a0a19...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>5</td>
      <td>[33981947707524, 34284951273604, 3428495127360...</td>
      <td>Proposition</td>
      <td>UKK</td>
      <td>21/04/2021</td>
      <td>01/04/2021</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>8769</th>
      <td>4026464993412</td>
      <td>aa5e21db3186dcd84c161719c5ade8a19adb853ea8bfef...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>3</td>
      <td>[33803540725892, 34284950519940, 3437091504141...</td>
      <td>Proposition</td>
      <td>UKF</td>
      <td>19/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8770</th>
      <td>4026553434244</td>
      <td>14be3833c19e0a1fd7e6db0e5375a3d1dcc9efafcb0e69...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>11</td>
      <td>[39283356663940, 39283356663940, 4015514504410...</td>
      <td>Top Up</td>
      <td>None</td>
      <td>02/02/2022</td>
      <td>01/02/2022</td>
      <td>6.0</td>
      <td>6.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>8771</th>
      <td>4026656030852</td>
      <td>500027bf392bfa9ef527919569fba44904d429155b7cf4...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>4</td>
      <td>[33824368033924, 33824368033924, 3382436803392...</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>01/03/2021</td>
      <td>01/03/2021</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>[33826472558724, 34037939437700, 3428495186342...</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>8773 rows × 15 columns</p>
</div>




```python
#transform lists of columns into multiple rows
df_users_merged = df_users_merged.explode("ordered_items")
```


```python
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>ordered_items</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618849693828</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618860179588</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618874040452</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618907005060</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618907005060</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34537169453188</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39368665432196</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39403033428100</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39459281272964</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39830155034756</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>107958 rows × 15 columns</p>
</div>




```python
#check missing values
df_users_merged.isna().sum()
```




    id                           0
    user_id                      0
    created_at                   0
    order_date                   0
    user_order_seq               0
    ordered_items                0
    user_segment                 0
    user_nuts1                 810
    first_ordered_at             0
    customer_cohort_month        0
    count_people             96322
    count_adults             96322
    count_children           96322
    count_babies             96322
    count_pets               96322
    dtype: int64




```python
#check duplicates
df_users_merged.loc[df_users_merged.duplicated()]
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>ordered_items</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618907005060</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>0</th>
      <td>2204073066628</td>
      <td>62e271062eb827e411bd73941178d29b022f5f2de9d37f...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618956746884</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2204707520644</td>
      <td>bf591c887c46d5d3513142b6a855dd7ffb9cc00697f6f5...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618905202820</td>
      <td>Proposition</td>
      <td>UKM</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2204707520644</td>
      <td>bf591c887c46d5d3513142b6a855dd7ffb9cc00697f6f5...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618995413124</td>
      <td>Proposition</td>
      <td>UKM</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2204838822020</td>
      <td>329f08c66abb51f8c0b8a9526670da2d94c0c6eef06700...</td>
      <td>30/04/2020</td>
      <td>30/04/2020</td>
      <td>1</td>
      <td>33618897666180</td>
      <td>Top Up</td>
      <td>UKF</td>
      <td>30/04/2020</td>
      <td>01/04/2020</td>
      <td>4.0</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>8771</th>
      <td>4026656030852</td>
      <td>500027bf392bfa9ef527919569fba44904d429155b7cf4...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>4</td>
      <td>33824368033924</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>01/03/2021</td>
      <td>01/03/2021</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8771</th>
      <td>4026656030852</td>
      <td>500027bf392bfa9ef527919569fba44904d429155b7cf4...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>4</td>
      <td>33824368033924</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>01/03/2021</td>
      <td>01/03/2021</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8771</th>
      <td>4026656030852</td>
      <td>500027bf392bfa9ef527919569fba44904d429155b7cf4...</td>
      <td>13/03/2022</td>
      <td>13/03/2022</td>
      <td>4</td>
      <td>33824368033924</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>01/03/2021</td>
      <td>01/03/2021</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34537169453188</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>8772</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34537169453188</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>24146 rows × 15 columns</p>
</div>




```python
#remove duplicated
df_users_merged = (
    df_users_merged
    .drop_duplicates(subset=['user_id', 'ordered_items'])
    .reset_index(drop=True)
)

```


```python
df_users_merged.isna().sum()
```




    id                           0
    user_id                      0
    created_at                   0
    order_date                   0
    user_order_seq               0
    ordered_items                0
    user_segment                 0
    user_nuts1                 595
    first_ordered_at             0
    customer_cohort_month        0
    count_people             62745
    count_adults             62745
    count_children           62745
    count_babies             62745
    count_pets               62745
    dtype: int64




```python
#Rename columns
df_users_merged= df_users_merged.rename(columns={'ordered_items': 'variant_id'})
```


```python
df_users_merged.isna().sum()
```




    id                           0
    user_id                      0
    created_at                   0
    order_date                   0
    user_order_seq               0
    variant_id                   0
    user_segment                 0
    user_nuts1                 595
    first_ordered_at             0
    customer_cohort_month        0
    count_people             62745
    count_adults             62745
    count_children           62745
    count_babies             62745
    count_pets               62745
    dtype: int64




```python
#merge orders and users df to see cutomers' info
df_users_merged = df_users_merged.merge(df_inventory, on="variant_id", how="inner")
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>variant_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>count_people</th>
      <th>count_adults</th>
      <th>count_children</th>
      <th>count_babies</th>
      <th>count_pets</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>tags</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>03/05/2020</td>
      <td>03/05/2020</td>
      <td>1</td>
      <td>33667238658180</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>03/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>4.19</td>
      <td>5.10</td>
      <td>listerine</td>
      <td>dental</td>
      <td>[mouthwash]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206054020</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>17.99</td>
      <td>20.65</td>
      <td>ecover</td>
      <td>delicates-stain-remover</td>
      <td>[cruelty-free, delicates-stain-remover, eco, v...</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206283396</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>9.99</td>
      <td>12.00</td>
      <td>ecover</td>
      <td>fabric-softener-freshener</td>
      <td>[cruelty-free, eco, fabric-softener-freshener,...</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>39459277602948</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>5.79</td>
      <td>5.98</td>
      <td>ecloth</td>
      <td>cleaning-products</td>
      <td>[eco, sponges-cloths-gloves]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2219446730884</td>
      <td>7ce6569d75a8bc75b72516e059edecb0bc2245750bfa68...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667216572548</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>2.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>5.79</td>
      <td>5.92</td>
      <td>faithinnature</td>
      <td>haircare</td>
      <td>[conditioner, cruelty-free, eco, vegan]</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>57703</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>33826472558724</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.99</td>
      <td>4.09</td>
      <td>profusion</td>
      <td>cooking-ingredients</td>
      <td>[salt-pepper, vegan]</td>
    </tr>
    <tr>
      <th>57704</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34441183166596</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>1.99</td>
      <td>2.00</td>
      <td>matthewscotswoldflour</td>
      <td>home-baking</td>
      <td>[christmas, flour]</td>
    </tr>
    <tr>
      <th>57705</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39403033428100</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>3.29</td>
      <td>3.40</td>
      <td>napolina</td>
      <td>tins-packaged-foods</td>
      <td>[beans-pulses-lentils, discontinue, gluten-fre...</td>
    </tr>
    <tr>
      <th>57706</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39459281272964</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>[bathroom-limescale-cleaner, refills]</td>
    </tr>
    <tr>
      <th>57707</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39830155034756</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>[kitchen-oven-cleaner, refills]</td>
    </tr>
  </tbody>
</table>
<p>57708 rows × 20 columns</p>
</div>




```python
df_users_merged.isna().sum()
```




    id                           0
    user_id                      0
    created_at                   0
    order_date                   0
    user_order_seq               0
    variant_id                   0
    user_segment                 0
    user_nuts1                 465
    first_ordered_at             0
    customer_cohort_month        0
    count_people             52337
    count_adults             52337
    count_children           52337
    count_babies             52337
    count_pets               52337
    price                        0
    compare_at_price             0
    vendor                       0
    product_type                 0
    tags                         0
    dtype: int64




```python
df_users_merged.info()
```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 70350 entries, 0 to 70349
    Data columns (total 20 columns):
     #   Column                 Non-Null Count  Dtype  
    ---  ------                 --------------  -----  
     0   id                     70350 non-null  int64  
     1   user_id                70350 non-null  object 
     2   created_at             70350 non-null  object 
     3   order_date             70350 non-null  object 
     4   user_order_seq         70350 non-null  int64  
     5   variant_id             70350 non-null  object 
     6   user_segment           70350 non-null  object 
     7   user_nuts1             69838 non-null  object 
     8   first_ordered_at       70350 non-null  object 
     9   customer_cohort_month  70350 non-null  object 
     10  count_people           7394 non-null   float64
     11  count_adults           7394 non-null   float64
     12  count_children         7394 non-null   float64
     13  count_babies           7394 non-null   float64
     14  count_pets             7394 non-null   float64
     15  price                  70350 non-null  float64
     16  compare_at_price       70350 non-null  float64
     17  vendor                 70350 non-null  object 
     18  product_type           70350 non-null  object 
     19  tags                   70350 non-null  object 
    dtypes: float64(7), int64(2), object(11)
    memory usage: 10.7+ MB



```python
df_users_merged = df_users_merged.drop(['tags', 'count_people', 'count_adults', 'count_children', 'count_babies', 'count_pets'], axis = 1)
```


```python
df_users_merged.loc[df_users_merged.duplicated()]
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>variant_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
    </tr>
  </thead>
  <tbody>
  </tbody>
</table>
</div>




```python
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>variant_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>03/05/2020</td>
      <td>03/05/2020</td>
      <td>1</td>
      <td>33667238658180</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>03/05/2020</td>
      <td>01/05/2020</td>
      <td>4.19</td>
      <td>5.10</td>
      <td>listerine</td>
      <td>dental</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206054020</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>17.99</td>
      <td>20.65</td>
      <td>ecover</td>
      <td>delicates-stain-remover</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206283396</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>9.99</td>
      <td>12.00</td>
      <td>ecover</td>
      <td>fabric-softener-freshener</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>39459277602948</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>5.79</td>
      <td>5.98</td>
      <td>ecloth</td>
      <td>cleaning-products</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2219446730884</td>
      <td>7ce6569d75a8bc75b72516e059edecb0bc2245750bfa68...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667216572548</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>01/05/2020</td>
      <td>5.79</td>
      <td>5.92</td>
      <td>faithinnature</td>
      <td>haircare</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>57703</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>33826472558724</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>3.99</td>
      <td>4.09</td>
      <td>profusion</td>
      <td>cooking-ingredients</td>
    </tr>
    <tr>
      <th>57704</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34441183166596</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>1.99</td>
      <td>2.00</td>
      <td>matthewscotswoldflour</td>
      <td>home-baking</td>
    </tr>
    <tr>
      <th>57705</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39403033428100</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>3.29</td>
      <td>3.40</td>
      <td>napolina</td>
      <td>tins-packaged-foods</td>
    </tr>
    <tr>
      <th>57706</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39459281272964</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
    </tr>
    <tr>
      <th>57707</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39830155034756</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>01/01/2022</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
    </tr>
  </tbody>
</table>
<p>57708 rows × 14 columns</p>
</div>




```python
df_users_merged.columns
```




    Index(['id', 'user_id', 'created_at', 'order_date', 'user_order_seq',
           'variant_id', 'user_segment', 'user_nuts1', 'first_ordered_at',
           'customer_cohort_month', 'price', 'compare_at_price', 'vendor',
           'product_type'],
          dtype='object')




```python
df_users_merged["customer_cohort_month"] = pd.to_datetime(
    df_users_merged["customer_cohort_month"], errors="coerce"
).dt.strftime("%B %Y")
```

<h2> Univariate analysis <h2>


```python
ax = df_users_merged["product_type"].value_counts() \
.head(10) \
.plot(kind="barh", title = 'Top 10 ordered products')
ax.set_xlabel('Count')
ax.set_ylabel('Product Type')
```




    Text(0, 0.5, 'Product Type')




    
![png](module_2_eda_files/module_2_eda_34_1.png)
    



```python
#distribution to see price and detect ouliers or price clusters
ax = df_users_merged['price'].plot(kind='hist', bins =20, 
                              title = "Product Price")
ax.set_xlabel('Price')
```




    Text(0.5, 0, 'Price')




    
![png](module_2_eda_files/module_2_eda_35_1.png)
    


<h3>Interpretation:<h3>
    <h5>1. Majority of products costs between 1-10 mon units correlated with the top 10 ordered products (cleaning products, toilet-roll)<h5>
    <h5>2. As price rises, freq decreases<h5>
    <h5>3. Right-skewed distribution, more small values and fewer large values<h5>
    <h5>4. Outliers (values over 40, check)<h5>


```python
print(df_users_merged['order_date'].isna().sum())
```

    0


<h3>Outlier detection<h3>


```python
#Outlier detection
df_users_merged['price'].describe()
```




    count    57708.000000
    mean         4.974401
    std          4.220594
    min          0.570000
    25%          2.490000
    50%          3.490000
    75%          5.890000
    max         59.990000
    Name: price, dtype: float64




```python
Q1 = df_users_merged['price'].quantile(0.25)
Q3 = df_users_merged['price'].quantile(0.75)
Q1, Q3
```




    (2.49, 5.89)




```python
IQR = Q3 - Q1
IQR
```




    3.3999999999999995




```python
lower_limit = Q1 - 1.5*IQR
upper_limit = Q3 + 1.5*IQR
lower_limit, upper_limit
```




    (-2.6099999999999994, 10.989999999999998)




```python
outliers = df_users_merged[(df_users_merged["price"] < lower_limit) |
                           (df_users_merged["price"] > upper_limit)]

outliers.sort_values("price", ascending=False).head(10)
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>variant_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>53068</th>
      <td>3994223476868</td>
      <td>75c6f146a0925fedd1793b3ecd7775f2500a44ed6af6fc...</td>
      <td>13/02/2022</td>
      <td>13/02/2022</td>
      <td>15</td>
      <td>39397851070596</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>10/07/2021</td>
      <td>January 2021</td>
      <td>59.99</td>
      <td>60.00</td>
      <td>childsfarm</td>
      <td>baby-kids-toiletries</td>
    </tr>
    <tr>
      <th>56894</th>
      <td>4019168772228</td>
      <td>fc4293b96530edd88eb37141ddef85d9acdc18bcdf0a7e...</td>
      <td>06/03/2022</td>
      <td>06/03/2022</td>
      <td>1</td>
      <td>39397851037828</td>
      <td>Top Up</td>
      <td>UKE</td>
      <td>06/03/2022</td>
      <td>January 2022</td>
      <td>59.99</td>
      <td>60.00</td>
      <td>childsfarm</td>
      <td>baby-kids-toiletries</td>
    </tr>
    <tr>
      <th>37533</th>
      <td>3890470748292</td>
      <td>cfc2015206a31fe445c2882b271a1b6daafac411f77480...</td>
      <td>23/11/2021</td>
      <td>23/11/2021</td>
      <td>1</td>
      <td>39690868326532</td>
      <td>Top Up</td>
      <td>UKJ</td>
      <td>23/11/2021</td>
      <td>January 2021</td>
      <td>49.99</td>
      <td>54.86</td>
      <td>various</td>
      <td>mixed-bundles</td>
    </tr>
    <tr>
      <th>22967</th>
      <td>3779830939780</td>
      <td>8387474ae055ad5fa94b98ea7afb5ee32e1a5d300c1548...</td>
      <td>03/08/2021</td>
      <td>03/08/2021</td>
      <td>1</td>
      <td>39310694514820</td>
      <td>Top Up</td>
      <td>UKM</td>
      <td>03/08/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>haircare</td>
    </tr>
    <tr>
      <th>26989</th>
      <td>3836411248772</td>
      <td>9fac30a5604c2eadd8d060937fe8d8296ef52f0f5fa1e3...</td>
      <td>01/10/2021</td>
      <td>01/10/2021</td>
      <td>3</td>
      <td>39310694514820</td>
      <td>Top Up</td>
      <td>UKJ</td>
      <td>12/04/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>haircare</td>
    </tr>
    <tr>
      <th>16175</th>
      <td>3699178832004</td>
      <td>27f8e9f4070a0ddd676b1c244493dce22d3660c956bb6a...</td>
      <td>05/05/2021</td>
      <td>05/05/2021</td>
      <td>2</td>
      <td>39310694416516</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>16/02/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>bath-shower-gel</td>
    </tr>
    <tr>
      <th>17203</th>
      <td>3709599907972</td>
      <td>505f5809d093f507626df3fc4af3fc3f8063659b61a38a...</td>
      <td>17/05/2021</td>
      <td>17/05/2021</td>
      <td>1</td>
      <td>39310694482052</td>
      <td>Top Up</td>
      <td>UKF</td>
      <td>17/05/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>bath-shower-gel</td>
    </tr>
    <tr>
      <th>31186</th>
      <td>3862336110724</td>
      <td>1e4af71107361fa9fdab319f6ed33f8e8d9e5e666e73bb...</td>
      <td>27/10/2021</td>
      <td>26/10/2021</td>
      <td>1</td>
      <td>39310694318212</td>
      <td>Top Up</td>
      <td>UKJ</td>
      <td>27/10/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>haircare</td>
    </tr>
    <tr>
      <th>34937</th>
      <td>3874678014084</td>
      <td>876c9cf7ea288a74459331a979ff99cd3ca53932656082...</td>
      <td>09/11/2021</td>
      <td>09/11/2021</td>
      <td>2</td>
      <td>39310694318212</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>29/10/2021</td>
      <td>January 2021</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>haircare</td>
    </tr>
    <tr>
      <th>25897</th>
      <td>3822635319428</td>
      <td>b24e3933fea720c1fabcb03d097698d5ab946b9a6b3486...</td>
      <td>18/09/2021</td>
      <td>18/09/2021</td>
      <td>10</td>
      <td>39310694482052</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>23/10/2020</td>
      <td>January 2020</td>
      <td>47.99</td>
      <td>50.00</td>
      <td>faithinnature</td>
      <td>bath-shower-gel</td>
    </tr>
  </tbody>
</table>
</div>




```python
df_users_merged.boxplot(column = 'price')
plt.title('BloxPlot Px w/Ouliers')
plt.show()

```


    
![png](module_2_eda_files/module_2_eda_44_0.png)
    


<h4>Not considered them as outliers, as these products are more expensive but within a normal range<h4>


```python
df_users_merged["descuento_pct"] = (
    (df_users_merged["compare_at_price"] - df_users_merged["price"])
    / df_users_merged["compare_at_price"]
) * 100
```


```python
df_users_merged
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>variant_id</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>descuento_pct</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2215889436804</td>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>03/05/2020</td>
      <td>03/05/2020</td>
      <td>1</td>
      <td>33667238658180</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>03/05/2020</td>
      <td>January 2020</td>
      <td>4.19</td>
      <td>5.10</td>
      <td>listerine</td>
      <td>dental</td>
      <td>17.843137</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206054020</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>January 2020</td>
      <td>17.99</td>
      <td>20.65</td>
      <td>ecover</td>
      <td>delicates-stain-remover</td>
      <td>12.881356</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667206283396</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>January 2020</td>
      <td>9.99</td>
      <td>12.00</td>
      <td>ecover</td>
      <td>fabric-softener-freshener</td>
      <td>16.750000</td>
    </tr>
    <tr>
      <th>3</th>
      <td>2217346236548</td>
      <td>66a7b6a77952abc3ef3246da56fb148814704a3c2b420c...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>39459277602948</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>January 2020</td>
      <td>5.79</td>
      <td>5.98</td>
      <td>ecloth</td>
      <td>cleaning-products</td>
      <td>3.177258</td>
    </tr>
    <tr>
      <th>4</th>
      <td>2219446730884</td>
      <td>7ce6569d75a8bc75b72516e059edecb0bc2245750bfa68...</td>
      <td>04/05/2020</td>
      <td>04/05/2020</td>
      <td>1</td>
      <td>33667216572548</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>04/05/2020</td>
      <td>January 2020</td>
      <td>5.79</td>
      <td>5.92</td>
      <td>faithinnature</td>
      <td>haircare</td>
      <td>2.195946</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>57703</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>33826472558724</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>January 2022</td>
      <td>3.99</td>
      <td>4.09</td>
      <td>profusion</td>
      <td>cooking-ingredients</td>
      <td>2.444988</td>
    </tr>
    <tr>
      <th>57704</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>34441183166596</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>January 2022</td>
      <td>1.99</td>
      <td>2.00</td>
      <td>matthewscotswoldflour</td>
      <td>home-baking</td>
      <td>0.500000</td>
    </tr>
    <tr>
      <th>57705</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39403033428100</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>January 2022</td>
      <td>3.29</td>
      <td>3.40</td>
      <td>napolina</td>
      <td>tins-packaged-foods</td>
      <td>3.235294</td>
    </tr>
    <tr>
      <th>57706</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39459281272964</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>January 2022</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>50.111111</td>
    </tr>
    <tr>
      <th>57707</th>
      <td>4026732413060</td>
      <td>faaad4bc113fe7e0a888a0d3535877d3c692f591882c25...</td>
      <td>14/03/2022</td>
      <td>14/03/2022</td>
      <td>3</td>
      <td>39830155034756</td>
      <td>Top Up</td>
      <td>UKD</td>
      <td>02/01/2022</td>
      <td>January 2022</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>50.111111</td>
    </tr>
  </tbody>
</table>
<p>57708 rows × 15 columns</p>
</div>




```python
df_users_merged['descuento_pct'].describe()
```




    count    57708.000000
    mean        12.525469
    std         12.341255
    min          0.000000
    25%          2.914508
    50%          8.709677
    75%         19.662921
    max         62.241379
    Name: descuento_pct, dtype: float64



<h2>Relationships<h2>


```python
df_users_merged["descuento_pct"].hist(bins=30)
plt.title("Distribution of discount rate")
plt.xlabel("% of discount")
plt.ylabel("Number of products")
plt.show()
```


    
![png](module_2_eda_files/module_2_eda_50_0.png)
    



```python
df_users_merged.groupby("product_type")["descuento_pct"].mean().sort_values(ascending=False).head(10)
```




    product_type
    suncare                      38.874924
    fabric-softener-freshener    29.629625
    bath-shower-gel              26.606466
    haircare                     25.923166
    washing-capsules             21.884641
    washing-liquid-gel           21.529100
    household-sundries           19.299172
    dishwashing                  19.000158
    dental                       18.274325
    skincare                     17.435432
    Name: descuento_pct, dtype: float64




```python
ax = df_users_merged.groupby("user_order_seq")["price"].mean().plot(kind="line", title= 'Average price per order number')
ax.set_xlabel('Price')
ax.set_ylabel('User order Number')
#user_order_seq = user order number (loyalty) 
```




    Text(0, 0.5, 'User order Number')




    
![png](module_2_eda_files/module_2_eda_52_1.png)
    



```python
#corr matrix with numeric variables
df_corr = df_users_merged[['price', 'user_order_seq','descuento_pct', 'compare_at_price']].dropna().corr()
df_corr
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
      <th>price</th>
      <th>user_order_seq</th>
      <th>descuento_pct</th>
      <th>compare_at_price</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>price</th>
      <td>1.000000</td>
      <td>-0.023893</td>
      <td>-0.035728</td>
      <td>0.975510</td>
    </tr>
    <tr>
      <th>user_order_seq</th>
      <td>-0.023893</td>
      <td>1.000000</td>
      <td>-0.054453</td>
      <td>-0.034369</td>
    </tr>
    <tr>
      <th>descuento_pct</th>
      <td>-0.035728</td>
      <td>-0.054453</td>
      <td>1.000000</td>
      <td>0.139424</td>
    </tr>
    <tr>
      <th>compare_at_price</th>
      <td>0.975510</td>
      <td>-0.034369</td>
      <td>0.139424</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>




```python
sns.heatmap(df_corr, annot=True)
```




    <Axes: >




    
![png](module_2_eda_files/module_2_eda_54_1.png)
    



```python
df_users_merged.groupby('vendor')['descuento_pct'].mean().sort_values(ascending=False).head(10)
```




    vendor
    herbalessences    50.125313
    nivea             47.120964
    tresemme          45.204885
    radox             42.296256
    ribena            40.450419
    vitacoco          37.227806
    cif               36.609015
    lenor             34.510409
    campari           34.191642
    originalsource    33.666667
    Name: descuento_pct, dtype: float64




```python
df_users_merged.shape
```




    (57708, 15)



<h2> Understanding the data <h2>
<h4> Asks questions about the data <h4>

<h4>- percentage of products marked as “regular” that end up being purchased<h4>
<h4>- Which products are most abandoned by users?<h4>
<h4>- percentage of users only buy once vs. repeat buyers<h4>

<h3>Analyse products regularity<h3>


```python
df_regular_products = df_regulars.merge(df_inventory, on="variant_id", how="inner")
df_regular_products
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
      <th>user_id</th>
      <th>variant_id</th>
      <th>created_at</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>tags</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>4594e99557113d5a1c5b59bf31b8704aafe5c7bd180b32...</td>
      <td>33667247341700</td>
      <td>2020-05-06 14:42:11</td>
      <td>3.49</td>
      <td>3.50</td>
      <td>method</td>
      <td>cleaning-products</td>
      <td>[cruelty-free, eco, vegan, window-glass-cleaner]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4594e99557113d5a1c5b59bf31b8704aafe5c7bd180b32...</td>
      <td>33667182493828</td>
      <td>2020-05-06 14:42:11</td>
      <td>4.29</td>
      <td>5.40</td>
      <td>bulldog</td>
      <td>skincare</td>
      <td>[cruelty-free, eco, facial-skincare, vegan]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>d883991facbc3b07b62da342d00c97d1e6cea8d2176695...</td>
      <td>33667198910596</td>
      <td>2020-07-06 10:12:08</td>
      <td>14.99</td>
      <td>16.55</td>
      <td>ecover</td>
      <td>dishwashing</td>
      <td>[cruelty-free, dishwasher-tablets, eco, vegan]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>66a195720d6988ff4d32155cc03631b84f68b34d3b0a1e...</td>
      <td>33826459320452</td>
      <td>2020-07-06 17:17:52</td>
      <td>5.09</td>
      <td>5.65</td>
      <td>treeoflife</td>
      <td>snacks-confectionery</td>
      <td>[christmas, nuts-dried-fruit-seeds, organic]</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0b7e02fee4b9e215da3bdae70050f20c5ffd18264454a5...</td>
      <td>33667247276164</td>
      <td>2020-07-18 16:56:55</td>
      <td>2.49</td>
      <td>3.00</td>
      <td>method</td>
      <td>hand-soap-sanitisers</td>
      <td>[cruelty-free, eco, hand-soap, vegan]</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>15029</th>
      <td>20a41b8fa616484b39812aaa377ea1b53247f6941c0586...</td>
      <td>39265878999172</td>
      <td>2022-03-13 16:02:13</td>
      <td>2.59</td>
      <td>2.75</td>
      <td>oceansaver</td>
      <td>cleaning-products</td>
      <td>[all-purpose-cleaner, cruelty-free, eco, vegan]</td>
    </tr>
    <tr>
      <th>15030</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>39459281272964</td>
      <td>2022-03-14 07:49:24</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>[bathroom-limescale-cleaner, refills]</td>
    </tr>
    <tr>
      <th>15031</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>33973246951556</td>
      <td>2022-03-14 07:49:24</td>
      <td>2.69</td>
      <td>2.75</td>
      <td>marigold</td>
      <td>cleaning-products</td>
      <td>[sponges-cloths-gloves]</td>
    </tr>
    <tr>
      <th>15032</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>39587297656964</td>
      <td>2022-03-14 07:49:24</td>
      <td>4.19</td>
      <td>4.29</td>
      <td>cooksco</td>
      <td>cooking-ingredients</td>
      <td>[christmas, discontinue, gluten-free, oils]</td>
    </tr>
    <tr>
      <th>15033</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>34415987753092</td>
      <td>2022-03-14 07:49:24</td>
      <td>10.99</td>
      <td>14.00</td>
      <td>vanish</td>
      <td>delicates-stain-remover</td>
      <td>[delicates-stain-remover]</td>
    </tr>
  </tbody>
</table>
<p>15034 rows × 8 columns</p>
</div>




```python
total_regulares = len(df_regular_products)
total_regulares
```




    15034




```python
regular_por_producto = df_regular_products.groupby('product_type')['user_id'].nunique()
regular_por_producto.head(10)
```




    product_type
    adult-incontinence        3
    baby-accessories         19
    baby-kids-toiletries     53
    baby-milk-formula        21
    baby-toddler-food        19
    bath-shower-gel         101
    beer                     44
    bin-bags                136
    biscuits-crackers       117
    cat-food                 58
    Name: user_id, dtype: int64




```python
regular_por_productos = (
    df_regular_products
    .groupby('product_type')['user_id']
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)
ax = regular_por_productos.plot(
    kind='barh',
    title='Top 10 products more regular'
)
ax.set_xlabel('Product Type')
ax.set_ylabel('Number of Users')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
```


    
![png](module_2_eda_files/module_2_eda_63_0.png)
    



```python
merged_regulars = df_regulars.merge(df_users_merged, on=['user_id', 'variant_id'], how='left', indicator=True)
merged_regulars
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
      <th>user_id</th>
      <th>variant_id</th>
      <th>created_at_x</th>
      <th>id</th>
      <th>created_at_y</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>descuento_pct</th>
      <th>_merge</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>33618848088196</td>
      <td>2020-04-30 15:07:03</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>1</th>
      <td>aed88fc0b004270a62ff1fe4b94141f6b1db1496dbb0c0...</td>
      <td>33667178659972</td>
      <td>2020-05-05 23:34:35</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>2</th>
      <td>68e872ff888303bff58ec56a3a986f77ddebdbe5c279e7...</td>
      <td>33619009208452</td>
      <td>2020-04-30 15:07:03</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>3</th>
      <td>aed88fc0b004270a62ff1fe4b94141f6b1db1496dbb0c0...</td>
      <td>33667305373828</td>
      <td>2020-05-05 23:34:35</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4594e99557113d5a1c5b59bf31b8704aafe5c7bd180b32...</td>
      <td>33667247341700</td>
      <td>2020-05-06 14:42:11</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>18100</th>
      <td>20a41b8fa616484b39812aaa377ea1b53247f6941c0586...</td>
      <td>39265878999172</td>
      <td>2022-03-13 16:02:13</td>
      <td>3.661392e+12</td>
      <td>24/03/2021</td>
      <td>24/03/2021</td>
      <td>1.0</td>
      <td>Proposition</td>
      <td>UKH</td>
      <td>24/03/2021</td>
      <td>January 2021</td>
      <td>2.59</td>
      <td>2.75</td>
      <td>oceansaver</td>
      <td>cleaning-products</td>
      <td>5.818182</td>
      <td>both</td>
    </tr>
    <tr>
      <th>18101</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>39459281272964</td>
      <td>2022-03-14 07:49:24</td>
      <td>3.892412e+12</td>
      <td>24/11/2021</td>
      <td>24/11/2021</td>
      <td>6.0</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>05/07/2021</td>
      <td>January 2021</td>
      <td>4.49</td>
      <td>9.00</td>
      <td>cif</td>
      <td>cleaning-products</td>
      <td>50.111111</td>
      <td>both</td>
    </tr>
    <tr>
      <th>18102</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>33973246951556</td>
      <td>2022-03-14 07:49:24</td>
      <td>3.834937e+12</td>
      <td>30/09/2021</td>
      <td>30/09/2021</td>
      <td>4.0</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>05/07/2021</td>
      <td>January 2021</td>
      <td>2.69</td>
      <td>2.75</td>
      <td>marigold</td>
      <td>cleaning-products</td>
      <td>2.181818</td>
      <td>both</td>
    </tr>
    <tr>
      <th>18103</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>39587297656964</td>
      <td>2022-03-14 07:49:24</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>18104</th>
      <td>ba068a3398230c10a98868ced1fcc5b889b21e6f112fd0...</td>
      <td>34415987753092</td>
      <td>2022-03-14 07:49:24</td>
      <td>3.784143e+12</td>
      <td>09/08/2021</td>
      <td>09/08/2021</td>
      <td>2.0</td>
      <td>Proposition</td>
      <td>UKI</td>
      <td>05/07/2021</td>
      <td>January 2021</td>
      <td>10.99</td>
      <td>14.00</td>
      <td>vanish</td>
      <td>delicates-stain-remover</td>
      <td>21.500000</td>
      <td>both</td>
    </tr>
  </tbody>
</table>
<p>18105 rows × 17 columns</p>
</div>




```python
#percentage of products marked as “regular” that end up being purchased
efectivity = (merged_regulars['_merge'] == 'both').mean() * 100
efectivity
```




    49.53880143606739




```python
efectividad_por_producto = (
    merged_regulars.groupby('product_type')['_merge']
    .apply(lambda x: (x == 'both').mean() * 100)
    .sort_values(ascending=False)
    .head(10)
)
efectividad_por_producto.plot(kind='barh', title='Top 10 productos con mayor efectividad')

```




    <Axes: title={'center': 'Top 10 productos con mayor efectividad'}, ylabel='product_type'>




    
![png](module_2_eda_files/module_2_eda_66_1.png)
    


<h3>Analyse abandoned products<h3>


```python
#transform lists of columns into multiple rows
df_abandoned = df_abandoned.explode("variant_id")
```


```python
df_abandoned_products = df_abandoned.merge(df_inventory, on="variant_id", how="inner")
df_abandoned_products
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
      <th>id</th>
      <th>user_id</th>
      <th>created_at</th>
      <th>variant_id</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>tags</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826472558724</td>
      <td>3.99</td>
      <td>4.09</td>
      <td>profusion</td>
      <td>cooking-ingredients</td>
      <td>[salt-pepper, vegan]</td>
    </tr>
    <tr>
      <th>1</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826474590340</td>
      <td>1.05</td>
      <td>1.19</td>
      <td>wholeearth</td>
      <td>tins-packaged-foods</td>
      <td>[b-corp, beans-pulses-lentils]</td>
    </tr>
    <tr>
      <th>2</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33667198976132</td>
      <td>12.99</td>
      <td>15.99</td>
      <td>ecover</td>
      <td>dishwashing</td>
      <td>[cruelty-free, dishwasher-tablets, eco, vegan]</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826427207812</td>
      <td>1.29</td>
      <td>1.49</td>
      <td>biona</td>
      <td>cooking-sauces</td>
      <td>[pasta-pizza-sauce, tinned-tomatoes-puree-pass...</td>
    </tr>
    <tr>
      <th>4</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33667302555780</td>
      <td>1.99</td>
      <td>2.22</td>
      <td>symphony</td>
      <td>bin-bags</td>
      <td>[bin-bags, eco, vegan]</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>29323</th>
      <td>22233846218884</td>
      <td>a4da55d51052411e54f98e1b90b19843121866abeaea76...</td>
      <td>2022-03-13 14:12:09</td>
      <td>39482337624196</td>
      <td>15.99</td>
      <td>18.00</td>
      <td>surf</td>
      <td>washing-powder</td>
      <td>[washing-powder]</td>
    </tr>
    <tr>
      <th>29324</th>
      <td>22233846218884</td>
      <td>a4da55d51052411e54f98e1b90b19843121866abeaea76...</td>
      <td>2022-03-13 14:12:09</td>
      <td>39607712153732</td>
      <td>8.99</td>
      <td>12.00</td>
      <td>comfort</td>
      <td>fabric-softener-freshener</td>
      <td>[fabric-softener-freshener, refills]</td>
    </tr>
    <tr>
      <th>29325</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>34284950519940</td>
      <td>9.99</td>
      <td>12.00</td>
      <td>fairy</td>
      <td>dishwashing</td>
      <td>[dishwasher-tablets]</td>
    </tr>
    <tr>
      <th>29326</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>39459281174660</td>
      <td>2.99</td>
      <td>4.47</td>
      <td>carex</td>
      <td>hand-soap-sanitisers</td>
      <td>[eco, hand-soap]</td>
    </tr>
    <tr>
      <th>29327</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>39482337558660</td>
      <td>12.99</td>
      <td>15.00</td>
      <td>bold</td>
      <td>washing-capsules</td>
      <td>[discontinue, trade-swap, washing-capsules]</td>
    </tr>
  </tbody>
</table>
<p>29328 rows × 9 columns</p>
</div>




```python
df_abandoned_merged = df_abandoned.merge(df_users_merged, on=['user_id', 'variant_id'], how='left', indicator=True)
df_abandoned_merged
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
      <th>id_x</th>
      <th>user_id</th>
      <th>created_at_x</th>
      <th>variant_id</th>
      <th>id_y</th>
      <th>created_at_y</th>
      <th>order_date</th>
      <th>user_order_seq</th>
      <th>user_segment</th>
      <th>user_nuts1</th>
      <th>first_ordered_at</th>
      <th>customer_cohort_month</th>
      <th>price</th>
      <th>compare_at_price</th>
      <th>vendor</th>
      <th>product_type</th>
      <th>descuento_pct</th>
      <th>order_month</th>
      <th>_merge</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826459287684</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>1</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826457616516</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>2</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33667192127620</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>3</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826412331140</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaT</td>
      <td>left_only</td>
    </tr>
    <tr>
      <th>4</th>
      <td>12858560217220</td>
      <td>5c4e5953f13ddc3bc9659a3453356155e5efe4739d7a2b...</td>
      <td>2020-05-20 13:53:24</td>
      <td>33826472558724</td>
      <td>2.276922e+12</td>
      <td>25/05/2020</td>
      <td>NaT</td>
      <td>1.0</td>
      <td>Proposition</td>
      <td>UKF</td>
      <td>25/05/2020</td>
      <td>January 2020</td>
      <td>3.99</td>
      <td>4.09</td>
      <td>profusion</td>
      <td>cooking-ingredients</td>
      <td>2.444988</td>
      <td>NaT</td>
      <td>both</td>
    </tr>
    <tr>
      <th>...</th>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
      <td>...</td>
    </tr>
    <tr>
      <th>42794</th>
      <td>22233846218884</td>
      <td>a4da55d51052411e54f98e1b90b19843121866abeaea76...</td>
      <td>2022-03-13 14:12:09</td>
      <td>39482337624196</td>
      <td>4.019956e+12</td>
      <td>07/03/2022</td>
      <td>2022-07-03</td>
      <td>1.0</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>07/03/2022</td>
      <td>January 2022</td>
      <td>15.99</td>
      <td>18.00</td>
      <td>surf</td>
      <td>washing-powder</td>
      <td>11.166667</td>
      <td>2022-07</td>
      <td>both</td>
    </tr>
    <tr>
      <th>42795</th>
      <td>22233846218884</td>
      <td>a4da55d51052411e54f98e1b90b19843121866abeaea76...</td>
      <td>2022-03-13 14:12:09</td>
      <td>39607712153732</td>
      <td>4.019956e+12</td>
      <td>07/03/2022</td>
      <td>2022-07-03</td>
      <td>1.0</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>07/03/2022</td>
      <td>January 2022</td>
      <td>8.99</td>
      <td>12.00</td>
      <td>comfort</td>
      <td>fabric-softener-freshener</td>
      <td>25.083333</td>
      <td>2022-07</td>
      <td>both</td>
    </tr>
    <tr>
      <th>42796</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>34284950519940</td>
      <td>4.020078e+12</td>
      <td>07/03/2022</td>
      <td>2022-07-03</td>
      <td>1.0</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>07/03/2022</td>
      <td>January 2022</td>
      <td>9.99</td>
      <td>12.00</td>
      <td>fairy</td>
      <td>dishwashing</td>
      <td>16.750000</td>
      <td>2022-07</td>
      <td>both</td>
    </tr>
    <tr>
      <th>42797</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>39459281174660</td>
      <td>4.020078e+12</td>
      <td>07/03/2022</td>
      <td>2022-07-03</td>
      <td>1.0</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>07/03/2022</td>
      <td>January 2022</td>
      <td>2.99</td>
      <td>4.47</td>
      <td>carex</td>
      <td>hand-soap-sanitisers</td>
      <td>33.109620</td>
      <td>2022-07</td>
      <td>both</td>
    </tr>
    <tr>
      <th>42798</th>
      <td>22233846317188</td>
      <td>c0e740ecabe7bd19eaed35b5ea9be7bc80c15f32124712...</td>
      <td>2022-03-13 14:12:10</td>
      <td>39482337558660</td>
      <td>4.020078e+12</td>
      <td>07/03/2022</td>
      <td>2022-07-03</td>
      <td>1.0</td>
      <td>Top Up</td>
      <td>UKI</td>
      <td>07/03/2022</td>
      <td>January 2022</td>
      <td>12.99</td>
      <td>15.00</td>
      <td>bold</td>
      <td>washing-capsules</td>
      <td>13.400000</td>
      <td>2022-07</td>
      <td>both</td>
    </tr>
  </tbody>
</table>
<p>42799 rows × 19 columns</p>
</div>




```python
total_abandonos = len(df_abandoned)
total_abandonos
```




    30869




```python
abandono_por_producto = df_abandoned_products.groupby('product_type')['user_id'].nunique()
abandono_por_producto.head()
```




    product_type
    adult-incontinence        7
    baby-accessories         68
    baby-kids-toiletries    232
    baby-milk-formula        67
    baby-toddler-food        78
    Name: user_id, dtype: int64




```python
abandono_por_producto = (
    df_abandoned_products
    .groupby('product_type')['user_id']
    .nunique()
    .sort_values(ascending=False)
    .head(10)
)
ax = abandono_por_producto.plot(
    kind='barh',
    title='Top 10 products most abandoned'
)

# 3️⃣ Personalizar ejes
ax.set_xlabel('Product Type')
ax.set_ylabel('Number of Users')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
```


    
![png](module_2_eda_files/module_2_eda_73_0.png)
    


<h3> Users One-time buyers vs recurring <h3>


```python
repeticiones = df_orders.groupby('user_id')['order_date'].nunique()
one_time = (repeticiones == 1).sum()
repeat = (repeticiones > 1).sum()

plt.bar(['1 compra', 'Recurrente'], [one_time, repeat])
plt.title('Usuarios por frecuencia de compra')
```




    Text(0.5, 1.0, 'Usuarios por frecuencia de compra')




    
![png](module_2_eda_files/module_2_eda_75_1.png)
    


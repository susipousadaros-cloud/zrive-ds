import pandas as pd
import os 
import logging
from pathlib import Path
from typing import Tuple

logger = logging.getLogger(__name__)
logger.setLevel = logging.INFO

consoleHandler = logging.StreamHandler()
logger.addHandler(consoleHandler)


project_root = Path(__file__).resolve().parents[2]

data_path = project_root/'data'/'feature_frame.parquet'

def load_dataset() -> pd.DataFrame:
    loading_file = data_path
    logger.info(f"Loading dataset from {loading_file}")
    return pd.read_parquet(loading_file)


def clean_dataset(df:pd.DataFrame, min_products: int =5) -> pd.DataFrame:
    order_size = df.groupby("order_id").outcome.sum()
    order_min = order_size[order_size >= min_products].index
    return df.loc[lambda x: x.order_id.isin(order_min)]


def build_feature_frame() -> pd.DataFrame:
    logger.info("Building feature frame")
    return(
        load_dataset()
        .pipe(clean_dataset)
        .assign(created_at=lambda x: pd.to_datetime(x.created_at))
        .assign(order_date=lambda x: pd.to_datetime(x.order_date).dt.date)
    )

target = "outcome"
features = ["ordered_before", "abandoned_before", "global_popularity", "set_as_regular"]

def temporal_split()  -> Tuple[pd.DataFrame, pd.Series,
                               pd.DataFrame, pd.Series,
                               pd.DataFrame, pd.Series]:
        df_selected = (
             build_feature_frame()
             .sort_values("order_date")
             .reset_index(drop=True)
        )
        
        cutoff_train = df_selected["order_date"].quantile(0.7)
        cutoff_val = df_selected["order_date"].quantile(0.9)
        
        train_df = df_selected[df_selected["order_date"]<= cutoff_train]
        
        val_df = df_selected[
              (df_selected["order_date"]>cutoff_train)&
              (df_selected["order_date"]<=cutoff_val)
        ]

        test_df = df_selected[df_selected["order_date"]>cutoff_val]
        
        x_train = train_df[features]
        y_train = train_df[target]
        
        x_val = val_df[features]
        y_val = val_df[target]
        
        x_test = test_df[features]
        y_test = test_df[target]
        
        return x_train, y_train, x_val, y_val, x_test, y_test
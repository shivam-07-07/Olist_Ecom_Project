import re
import string
import sqlite3
import pandas as pd
import numpy as np

def clean_text(text):
    """
    Cleans raw text by removing numbers, punctuation, and newlines.
    Used for Sentiment Analysis.
    """
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r'\n', ' ', text)
    text = re.sub(r'[0-9]', '', text)
    text = re.sub(f'[{re.escape(string.punctuation)}]', '', text)
    
    return text.strip()

def load_and_merge_data(data_path='data/'):
    """
    Loads Olist datasets into SQLite in-memory database and 
    performs joins using SQL instead of pandas merge.
    Includes sellers and geolocation data for distance calculation.
    """
    conn = sqlite3.connect(':memory:')
    
    try:
        # 1. Pre-process Geolocation (Average lat/lng per zip code to avoid duplicates)
        geo = pd.read_csv(f'{data_path}olist_geolocation_dataset.csv')
        geo_clean = geo.groupby('geolocation_zip_code_prefix')[['geolocation_lat', 'geolocation_lng']].mean().reset_index()
        geo_clean.to_sql('geo', conn, index=False)
        
        # 2. Load other tables
        pd.read_csv(f'{data_path}olist_orders_dataset.csv').to_sql('orders', conn, index=False)
        pd.read_csv(f'{data_path}olist_order_items_dataset.csv').to_sql('items', conn, index=False)
        pd.read_csv(f'{data_path}olist_products_dataset.csv').to_sql('products', conn, index=False)
        pd.read_csv(f'{data_path}product_category_name_translation.csv').to_sql('translation', conn, index=False)
        pd.read_csv(f'{data_path}olist_order_reviews_dataset.csv').to_sql('reviews', conn, index=False)
        pd.read_csv(f'{data_path}olist_customers_dataset.csv').to_sql('customers', conn, index=False)
        pd.read_csv(f'{data_path}olist_sellers_dataset.csv').to_sql('sellers', conn, index=False)

        # 3. Optimized Join Logic
        query = """
        SELECT o.*, i.*, p.*, t.*, r.*, c.*, s.*,
               gc.geolocation_lat as cust_lat, gc.geolocation_lng as cust_lng,
               gs.geolocation_lat as sell_lat, gs.geolocation_lng as sell_lng
        FROM orders o
        JOIN items i ON o.order_id = i.order_id
        LEFT JOIN products p ON i.product_id = p.product_id
        LEFT JOIN translation t ON p.product_category_name = t.product_category_name
        LEFT JOIN reviews r ON o.order_id = r.order_id
        LEFT JOIN customers c ON o.customer_id = c.customer_id
        LEFT JOIN sellers s ON i.seller_id = s.seller_id
        LEFT JOIN geo gc ON c.customer_zip_code_prefix = gc.geolocation_zip_code_prefix
        LEFT JOIN geo gs ON s.seller_zip_code_prefix = gs.geolocation_zip_code_prefix
        """
        df = pd.read_sql_query(query, conn)
        df = df.loc[:,~df.columns.duplicated()].copy()
        
    finally:
        conn.close()
        
    return df

def feature_engineering(df):
    """
    Enhanced feature engineering including geospatial distances,
    temporal features, and skewness correction.
    """
    # 1. Temporal conversion
    date_cols = ['order_purchase_timestamp','order_delivered_customer_date','order_estimated_delivery_date']
    for col in date_cols:
        df[col] = pd.to_datetime(df[col], errors='coerce')

    # 2. Manhattan Distance (Speedy approximation of real travel)
    df['distance_manhattan'] = (df['cust_lat'] - df['sell_lat']).abs() + (df['cust_lng'] - df['sell_lng']).abs()
    df['distance_manhattan'] = df['distance_manhattan'].fillna(df['distance_manhattan'].median())
    
    # 3. Time Features
    df['order_hour'] = df['order_purchase_timestamp'].dt.hour
    df['order_day_of_week'] = df['order_purchase_timestamp'].dt.dayofweek
    
    # 4. Standard Preprocessing
    df = df[df.order_status == 'delivered'].copy()
    
    # Target Features
    df['delivery_days'] = (df.order_delivered_customer_date - df.order_purchase_timestamp).dt.days
    df['is_late'] = (df.order_delivered_customer_date > df.order_estimated_delivery_date).astype(int)
    
    # 5. Skewness correction for best model behavior
    df['price_log'] = np.log1p(df['price'])
    df['freight_log'] = np.log1p(df['freight_value'])
    
    df.product_category_name_english = df.product_category_name_english.fillna('Unknown')
    
    # Filter 99th percentile outliers
    q99 = df.delivery_days.quantile(0.99)
    df = df[df.delivery_days <= q99].copy()
    
    return df
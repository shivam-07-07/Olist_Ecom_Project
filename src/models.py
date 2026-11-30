import joblib
import os
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from xgboost import XGBRegressor, XGBClassifier
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import silhouette_score, r2_score, recall_score

from sklearn.model_selection import GridSearchCV

def train_delivery_regression(X_train, y_train, X_test, y_test):
    """
    Tuning RandomForest and XGBoost with GridSearchCV (5-fold CV).
    Saves the best overall model based on R2 Score.
    """
    print("Tuning Delivery Regression (RandomForest vs XGBoost)...")
    
    # 1. Baseline RandomForest Search
    rf = RandomForestRegressor(random_state=42)
    rf_grid = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None],
        'min_samples_leaf': [1, 2]
    }
    rf_search = GridSearchCV(rf, rf_grid, scoring='r2', cv=5, n_jobs=-1)
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    rf_pred = best_rf.predict(X_test)
    rf_r2 = r2_score(y_test, rf_pred)
    print(f"RandomForest R2: {rf_r2:.4f} with params: {rf_search.best_params_}")
    
    # 2. XGBoost Search
    xgb = XGBRegressor(random_state=42)
    xgb_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.01, 0.1],
        'max_depth': [5, 7]
    }
    xgb_search = GridSearchCV(xgb, xgb_grid, scoring='r2', cv=5, n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    xgb_pred = best_xgb.predict(X_test)
    xgb_r2 = r2_score(y_test, xgb_pred)
    print(f"XGBoost R2: {xgb_r2:.4f} with params: {xgb_search.best_params_}")
    
    # 3. Competition Verdict
    if xgb_r2 > rf_r2:
        best_model = best_xgb
        print(f"Regression Winner: XGBoost (R2: {xgb_r2:.4f})")
        print(f"Best Params: {xgb_search.best_params_}")
    else:
        best_model = best_rf
        print(f"Regression Winner: RandomForest (R2: {rf_r2:.4f})")
        print(f"Best Params: {rf_search.best_params_}")
    
    joblib.dump(best_model, 'models/delivery_time_model.pkl')
    return best_model

def train_late_classification(X_train, y_train, X_test, y_test):
    """
    Tuning GradientBoosting and XGBoost with GridSearchCV (5-fold CV).
    Saves the best overall model based on Recall.
    """
    print("Tuning Late Classification (GBM vs XGBoost)...")
    
    weights = compute_sample_weight(class_weight='balanced', y=y_train)
    
    # 1. Baseline GBM Search
    gbm = GradientBoostingClassifier(random_state=42)
    gbm_grid = {
        'n_estimators': [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5]
    }
    # Using fit_params to pass sample weights to GBM if supported by GridSearch
    gbm_search = GridSearchCV(gbm, gbm_grid, scoring='recall', cv=5, n_jobs=-1)
    gbm_search.fit(X_train, y_train, sample_weight=weights)
    best_gbm = gbm_search.best_estimator_
    gbm_search_preds = best_gbm.predict(X_test)
    gbm_recall = recall_score(y_test, gbm_search_preds)
    
    # 2. XGBoost Search
    counts = np.bincount(y_train)
    ratio = counts[0] / counts[1]
    xgb = XGBClassifier(scale_pos_weight=ratio, random_state=42)
    xgb_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 7],
        'learning_rate': [0.05, 0.1]
    }
    xgb_search = GridSearchCV(xgb, xgb_grid, scoring='recall', cv=5, n_jobs=-1)
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    xgb_recall = recall_score(y_test, best_xgb.predict(X_test))
    
    # 3. Competition Verdict
    if xgb_recall > gbm_recall:
        best_model = best_xgb
        print(f"Classification Winner: XGBoost (Recall: {xgb_recall:.4f})")
        print(f"   Best Params: {xgb_search.best_params_}")
    else:
        best_model = best_gbm
        print(f"Classification Winner: GradientBoosting (Recall: {gbm_recall:.4f})")
        print(f"   Best Params: {gbm_search.best_params_}")
    
    joblib.dump(best_model, 'models/delivery_late_model.pkl')
    return best_model

def train_segmentation(rfm_scaled):
    """
    K-Means clustering for RFM segmentation.
    Using 4 clusters as identified by the elbow method in the 
    original project analysis for optimal behavior grouping.
    """
    kmeans = KMeans(n_clusters=4, init="k-means++", random_state=42, n_init=10)
    clusters = kmeans.fit_predict(rfm_scaled)
    score = silhouette_score(rfm_scaled, clusters)
    print(f"Segmentation Silhouette Score: {score:.4f}")
    joblib.dump(kmeans, 'models/customer_segmentation.pkl')
    return kmeans

def train_nlp_sentiment(X_text, y_sentiment):
    tfidf = TfidfVectorizer(max_features=5000)
    X_vec = tfidf.fit_transform(X_text)
    
    model = LogisticRegression(class_weight='balanced', random_state=42)
    model.fit(X_vec, y_sentiment)
    
    joblib.dump(model, 'models/sentiment_model.pkl')
    joblib.dump(tfidf, 'models/tfidf_vectorizer.pkl')
    print("NLP Model & Vectorizer Saved.")
    return model
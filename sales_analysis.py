"""
Sales & Customer Analytics Dashboard
Description: Comprehensive data cleaning, EDA, and business analysis
"""

import pandas as pd
import numpy as np

# Load Dataset
df = pd.read_csv("sales_data.csv")

print("Dataset Loaded Successfully")
print(f"Shape: {df.shape}")
print(df.head())

# Data Overview

print("\n" + "="*50)
print("DATASET OVERVIEW")
print("="*50)

print("\nColumns:")
print(df.columns.tolist())

print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# Data Cleaning & Feature Engineering

# Convert date column to datetime
df['date'] = pd.to_datetime(df['date'], format='%d-%m-%Y')

# Create time-based features
df['month'] = df['date'].dt.month
df['month_name'] = df['date'].dt.month_name()
df['quarter'] = df['date'].dt.quarter
df['year'] = df['date'].dt.year
df['day_of_week'] = df['date'].dt.day_name()

# Create business metrics
df['profit_margin'] = (df['profit'] / df['revenue'] * 100).round(2)
df['unit_profit'] = df['profit'] / df['quantity']

# Check missing values
print("\n" + "="*50)
print("DATA QUALITY CHECK")
print("="*50)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

print("\nUnique Counts:")
print(f"Customers: {df['customer_id'].nunique()}")
print(f"Products: {df['product_name'].nunique()}")
print(f"Categories: {df['category'].nunique()}")

# Monthly Sales Analysis

print("\n" + "="*50)
print("MONTHLY PERFORMANCE ANALYSIS")
print("="*50)

monthly_analysis = df.groupby(['month', 'month_name']).agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_quantity=('quantity', 'sum'),
    transaction_count=('transaction_id', 'count'),
    avg_order_value=('revenue', 'mean')
).reset_index()

print("\nMonthly Performance:")
print(monthly_analysis.round(2))

# Category Performance Analysis

print("\n" + "="*50)
print("CATEGORY PERFORMANCE")
print("="*50)

category_analysis = df.groupby('category').agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_quantity=('quantity', 'sum'),
    avg_profit_margin=('profit_margin', 'mean'),
    transaction_count=('transaction_id', 'count')
).sort_values('total_revenue', ascending=False).round(2)

print("\nCategory Analysis:")
print(category_analysis)

# Product Performance Analysis

print("\n" + "="*50)
print("PRODUCT PERFORMANCE")
print("="*50)

product_analysis = df.groupby(['category', 'product_name']).agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_quantity=('quantity', 'sum'),
    avg_profit_margin=('profit_margin', 'mean'),
    avg_unit_price=('unit_price', 'mean')
).sort_values('total_revenue', ascending=False).round(2)

print("\nTop 10 Products by Revenue:")
print(product_analysis.head(10))

# Customer Analysis

print("\n" + "="*50)
print("CUSTOMER ANALYSIS")
print("="*50)

customer_analysis = df.groupby('customer_id').agg(
    total_revenue=('revenue', 'sum'),
    total_profit=('profit', 'sum'),
    total_transactions=('transaction_id', 'count'),
    total_quantity=('quantity', 'sum'),
    first_purchase=('date', 'min'),
    last_purchase=('date', 'max'),
    avg_order_value=('revenue', 'mean')
).reset_index()

# Calculate customer lifetime
customer_analysis['customer_lifetime_days'] = (
    customer_analysis['last_purchase'] - customer_analysis['first_purchase']
).dt.days + 1

# RFM Analysis
customer_rfm = df.groupby('customer_id').agg(
    recency=('date', lambda x: (df['date'].max() - x.max()).days),
    frequency=('transaction_id', 'count'),
    monetary=('revenue', 'sum')
).reset_index()

print("\nTop 10 Customers by Revenue:")
print(customer_analysis.sort_values('total_revenue', ascending=False).head(10).round(2))

print(f"\nTotal Customers: {customer_analysis.shape[0]}")
print(f"Average Revenue per Customer: ${customer_analysis['total_revenue'].mean():.2f}")

# Profitability Analysis

print("\n" + "="*50)
print("PROFITABILITY ANALYSIS")
print("="*50)

print("\nOverall Profit Margin:")
overall_margin = (df['profit'].sum() / df['revenue'].sum() * 100)
print(f"{overall_margin:.2f}%")

# Profit margin by category
margin_by_category = df.groupby('category')['profit_margin'].mean().round(2)
print("\nAverage Profit Margin by Category:")
print(margin_by_category)

# Create output directory if needed
import os
output_dir = "../output"
os.makedirs(output_dir, exist_ok=True)

# Save key analysis to CSV
monthly_analysis.to_csv(f"{output_dir}/monthly_analysis.csv", index=False)
category_analysis.to_csv(f"{output_dir}/category_analysis.csv", index=True)
product_analysis.to_csv(f"{output_dir}/product_analysis.csv", index=True)
customer_analysis.to_csv(f"{output_dir}/customer_analysis.csv", index=False)

print("\n" + "="*50)
print("ANALYSIS SUMMARY")
print("="*50)

print(f"\n **Key Business Metrics:**")
print(f"• Total Revenue: ${df['revenue'].sum():,.2f}")
print(f"• Total Profit: ${df['profit'].sum():,.2f}")
print(f"• Total Transactions: {df.shape[0]:,}")
print(f"• Total Customers: {df['customer_id'].nunique():,}")
print(f"• Total Products: {df['product_name'].nunique()}")
print(f"• Overall Profit Margin: {overall_margin:.2f}%")
print(f"• Average Order Value: ${df['revenue'].mean():.2f}")

print(f"\n **Top Performing Categories:**")
for idx, row in category_analysis.iterrows():
    print(f"  {idx}: ${row['total_revenue']:,.2f} revenue (${row['total_profit']:,.2f} profit)")

print(f"\n **Customer Insights:**")
print(f"  • Repeat Customers: {(customer_analysis['total_transactions'] > 1).sum()}")
print(f"  • Average Transactions per Customer: {customer_analysis['total_transactions'].mean():.1f}")
print(f"  • Top Customer Revenue: ${customer_analysis['total_revenue'].max():,.2f}")


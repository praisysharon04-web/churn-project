# Power BI Dashboard Setup Guide

## 📊 Power BI Setup - Step by Step

### **Step 1: Import Your Data**

1. Open Power BI Desktop
2. **Home** → **Get Data** → **Text/CSV**
3. Browse to: `D:\churn-project\powerbi\powerbi_ready_data.csv`
4. Click **Load**

### **Step 2: Create DAX Measures**

1. In the **Fields pane** (right side), right-click your table name
2. Select **New Measure**
3. Copy-paste each formula below:

```dax
Total Customers = COUNTROWS('powerbi_ready_data')

Churn Rate % = AVERAGE('powerbi_ready_data'[churn_probability]) * 100

Revenue at Risk = SUMX(
    FILTER('powerbi_ready_data', 'powerbi_ready_data'[churn_flag] = 1),
    'powerbi_ready_data'[MonthlyCharges]
)

High Risk Customers = COUNTROWS(
    FILTER('powerbi_ready_data', 'powerbi_ready_data'[churn_probability] > 0.7)
)
```

### **Step 3: Create Visualizations**

#### **KPI Cards (Top Row)**

1. **Insert** → **Card** (add 4 cards)
2. Drag measures to each card:
   - Total Customers
   - Churn Rate %
   - Revenue at Risk
   - High Risk Customers

#### **Churn Probability Distribution**

1. **Insert** → **Column Chart**
2. **X-axis**: `churn_probability` (right-click → New Group → Bins)
3. **Y-axis**: Count of customerID
4. **Legend**: `churn_flag`

#### **Revenue at Risk by Risk Level**

1. **Insert** → **Bar Chart**
2. Create bins for `churn_probability` (0-0.3, 0.3-0.6, 0.6-1.0)
3. **X-axis**: Probability bins
4. **Y-axis**: Sum of MonthlyCharges

### **Step 4: Style Your Dashboard**

- **View** → **Themes** → **Custom** → Import your colors
- Background: #080E1C (dark)
- Accent: #c9a44c (gold)
- Text: #EAE4D0 (light)

### **Step 5: Add Filters**

- **Insert** → **Slicer**
- Add slicers for: `churn_flag`, probability ranges

## 🎯 Quick DAX Reference

**Where to paste DAX formulas:**

- Right-click table name in Fields pane
- Select "New Measure"
- Paste the formula
- Press Enter

**Your measures will appear in the Fields pane under your table name with a calculator icon (📐)**

## 📈 Recommended Visualizations

### KPI Cards (Top Row)

```
Total Customers = COUNTROWS(predictions)
Churn Rate = AVERAGE(predictions[churn_probability]) * 100
Revenue at Risk = SUMX(FILTER(predictions, predictions[churn_flag] = 1), predictions[MonthlyCharges])
High-Risk Customers = COUNTROWS(FILTER(predictions, predictions[churn_probability] > 0.7))
```

### Charts & Visualizations

#### 1. Churn Probability Distribution

- **Type**: Histogram/Column Chart
- **X-Axis**: Churn Probability (binned)
- **Y-Axis**: Count of Customers
- **Color**: By Churn Flag

#### 2. Churn by Contract Type

- **Type**: Stacked Bar Chart
- **X-Axis**: Contract Type
- **Y-Axis**: Count of Customers
- **Legend**: Churn Flag (Yes/No)

#### 3. Revenue at Risk by Tenure

- **Type**: Line Chart
- **X-Axis**: Tenure Groups
- **Y-Axis**: Sum of Monthly Charges (filtered by churn_flag = 1)

#### 4. High-Risk Customer Segments

- **Type**: Treemap or Sunburst
- **Group By**: Contract Type + Internet Service
- **Size**: Monthly Charges
- **Color**: Churn Probability

## 🎨 Dashboard Layout

```
┌─────────────────────────────────────────────────┐
│ KPI CARDS: Total Customers | Churn Rate | Revenue at Risk │
├─────────────────┬───────────────────────────────┤
│ Churn by        │ Churn Probability             │
│ Contract Type   │ Distribution                  │
│ (Bar Chart)     │ (Histogram)                   │
├─────────────────┴───────────────────────────────┤
│ Revenue at Risk by Tenure Groups (Line Chart)     │
├─────────────────┬───────────────────────────────┤
│ High-Risk       │ Customer Details Table         │
│ Segments        │ (Filtered >70% probability)    │
│ (Treemap)       │                                │
└─────────────────┴───────────────────────────────┘
```

## 📋 DAX Measures to Create

```dax
// Basic KPIs
Total Customers = COUNTROWS(predictions)
Churn Rate % = AVERAGE(predictions[churn_probability]) * 100
Revenue at Risk = SUMX(FILTER(predictions, predictions[churn_flag] = 1), predictions[MonthlyCharges])

// Risk Categories
High Risk Customers = COUNTROWS(FILTER(predictions, predictions[churn_probability] > 0.7))
Medium Risk Customers = COUNTROWS(FILTER(predictions, predictions[churn_probability] > 0.4 && predictions[churn_probability] <= 0.7))
Low Risk Customers = COUNTROWS(FILTER(predictions, predictions[churn_probability] <= 0.4))

// Churn Analysis
Churned Customers = COUNTROWS(FILTER(predictions, predictions[churn_flag] = 1))
Retained Customers = COUNTROWS(FILTER(predictions, predictions[churn_flag] = 0))
```

## 🔄 Refresh Process

1. **Run new predictions**:

   ```bash
   python -m src.predict random_forest --input data/telco.csv --output predictions.csv --sample-size 1000
   ```

2. **In Power BI**: Click "Refresh" to update with new data

3. **Schedule automatic refreshes** using Power BI Service

## 💡 Pro Tips

- **Color Scheme**: Use your app's colors (#080E1C dark, #c9a44c gold)
- **Filters**: Add slicers for Contract Type, Tenure Group, Monthly Charges range
- **Tooltips**: Show customer details on hover
- **Conditional Formatting**: Red for high-risk, green for low-risk
- **Export**: Publish to Power BI Service for sharing

## 📁 Files to Save

- `churn_dashboard.pbix` - Your Power BI file
- `dashboard_screenshots/` - Images of your visualizations
- `data_refresh_schedule.md` - How often to update predictions

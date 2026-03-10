import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Read CSV file
data = pd.read_csv("sales_data2.csv")

print("First 5 rows:")
print(data.head())


# 2. Total and Average Sales (Revenue)
total_sales = data["Revenue"].sum()
avg_sales = data["Revenue"].mean()

print("Total Sales:", total_sales)
print("Average Sales:", avg_sales)


# 3. Highest and Lowest Sales Month
monthly_sales = data.groupby("Month")["Revenue"].sum()

highest_month = monthly_sales.idxmax()
lowest_month = monthly_sales.idxmin()

print("Highest Sales Month:", highest_month)
print("Lowest Sales Month:", lowest_month)


# 4. Filter sales greater than threshold
threshold = 2000
high_sales = data[data["Revenue"] > threshold]

print("Sales greater than threshold:")
print(high_sales.head())


# 5. Convert sales to NumPy array and compute statistics
sales_array = np.array(data["Revenue"])

print("Mean:", np.mean(sales_array))
print("Standard Deviation:", np.std(sales_array))
print("Maximum:", np.max(sales_array))
print("Minimum:", np.min(sales_array))


# 6. Bar chart for product sales comparison
product_sales = data.groupby("Product")["Revenue"].sum().head(5)

plt.bar(product_sales.index, product_sales.values)
plt.title("Product Sales Comparison")
plt.xlabel("Product")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.show()


# 7. Line graph for monthly sales trend
plt.plot(monthly_sales.index, monthly_sales.values, marker='o')
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.xticks(rotation=45)
plt.show()


# 8. Correlation between Cost and Revenue
correlation = data["Cost"].corr(data["Revenue"])
print("Correlation between Cost and Revenue:", correlation)


# 9. Matrix multiplication example
A = np.array([[1,2],[3,4]])
B = np.array([[5,6],[7,8]])

result = np.matmul(A,B)

print("Matrix Multiplication Result:")
print(result)
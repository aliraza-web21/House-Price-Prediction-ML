import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
df = pd.read_csv("Housing.csv")
print(df["area"].corr(df["price"]))
print(df.corr(numeric_only=True))
correlation = df.corr(numeric_only=True)

price_corr = correlation["price"].drop("price")

price_corr.plot(kind="bar", color="skyblue")

plt.title("Features vs House Price Correlation")
plt.xlabel("Features")
plt.ylabel("Correlation")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.savefig("Correlation.jpg")
plt.show()

x = df["area"]
y = df["price"]
# scatter plot
plt.scatter(x,y, color ="blue")
plt.title("Price VS Area")
plt.xlabel("Area")
plt.ylabel("Total Price")
plt.grid()

plt.savefig("Price vs area.jpg")
plt.show()


# histogram 

counts, bins, patches = plt.hist(
    df["price"],
    bins=20,
    color="skyblue",
    edgecolor="black"
)

for count, patch in zip(counts, patches):
    plt.text(
        patch.get_x() + patch.get_width() / 2,
        count,
        int(count),
        ha="center",
        va="bottom"
    )

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Number of Houses")
plt.grid(axis="y")
plt.savefig("House Price Distribution")
plt.show()

# bedroom vs price
plt.scatter(df["bedrooms"], df["price"])

plt.title("Bedrooms vs House Price")
plt.xlabel("Number of Bedrooms")
plt.ylabel("House Price")

plt.grid()
plt.savefig("Bedroom Vs House Price")
plt.show()

y = df.groupby("bedrooms")["price"].mean()
x= y.index
plt.bar(x,y)
plt.title("Average prices by Bedrooms")
plt.xlabel("No of Bedrooms")
plt.ylabel("Total Prices")
plt.grid(axis="y")
plt.savefig("Average Prices by Bedrooms")
plt.show()

y = df.groupby("furnishingstatus")["price"].mean()
x = y.index
plt.bar(x,y)
plt.xlabel("Furnishing Status")
plt.ylabel("Total Price")
plt.grid(axis="y")
plt.savefig("Furnishing Status")
plt.show()

y = df.groupby("airconditioning")["price"].mean()
x = y.index

plt.bar(x, y)
plt.title("Air Conditioning vs House Price")
plt.xlabel("Air Conditioning")
plt.ylabel("Average Price")
plt.savefig("Air Conditioning Vs House Price")
plt.show()

y = df.groupby("prefarea")["price"].mean()
x = y.index

plt.bar(x, y)
plt.title("Prefer Area VS House Price")
plt.xlabel("Area Prefer")
plt.ylabel("Total Price")
plt.savefig("Prefer Area VS House Price")
plt.show()


import pandas as pd
import random

random.seed(42)

restaurants = {
    "Spice Garden": ["Indian", "Biryani"],
    "Pizza Palace": ["Italian", "Pizza"],
    "Burger Hub": ["Fast Food", "Burgers"],
    "Dragon Wok": ["Chinese", "Noodles"],
    "Dosa Corner": ["South Indian", "Dosa"],
}

comments = [
    "Food was delicious and fresh.",
    "Delivery was very late.",
    "Food arrived cold.",
    "Packaging was damaged.",
    "Very expensive for the quantity.",
    "Great taste and quick delivery.",
    "The order was missing an item.",
    "Food quality was poor.",
    "Delivery was smooth and on time.",
    "The food was oily and tasteless.",
    "Packaging leaked during delivery.",
    "Excellent service and tasty food.",
    "The portion size was too small.",
    "Delivery took too long.",
    "Food was fresh but packaging was bad.",
]

rows = []

for order_id in range(1, 151):
    restaurant = random.choice(list(restaurants.keys()))
    cuisine = random.choice(restaurants[restaurant])

    food_rating = random.randint(1, 5)
    delivery_rating = random.randint(1, 5)

    delivery_minutes = random.randint(15, 90)
    comment = random.choice(comments)

    rows.append({
        "order_id": order_id,
        "restaurant": restaurant,
        "cuisine": cuisine,
        "delivery_minutes": delivery_minutes,
        "food_rating": food_rating,
        "delivery_rating": delivery_rating,
        "comment": comment
    })

df = pd.DataFrame(rows)

df.to_csv("data/delivery_ratings.csv", index=False)

print("Dataset created successfully!")
print("Total orders:", len(df))
print(df.head())

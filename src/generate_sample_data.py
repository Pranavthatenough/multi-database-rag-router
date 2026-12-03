"""
generate_sample_data.py
Builds a synthetic e-commerce dataset with two genuinely different data
sources, plus the labelled sets used to train and evaluate every stage:

  data/company.db              SQLite: customers, products, orders (with dates)
  data/docs/*.txt              12 multi-section policy / FAQ documents
  data/labeled_queries.json    ~600 templated router-training queries
  data/router_test.json        hand-written router test queries, worded
                               differently from the templates (never trained on)
  data/retrieval_eval.json     paraphrased questions + the passage that answers them
  data/e2e_eval.json           questions with facts the final answer must contain,
                               computed directly from the database

Everything is relative to a fixed reference date (TODAY) so return windows,
warranties and "recent orders" are reproducible.

Why the evaluation sets are separate
------------------------------------
The original project scored the router on the same 50 queries it was trained
on, which inflates accuracy. Here the router trains only on templated
queries, and is scored on hand-written questions phrased in ways the
templates never use, so the reported number reflects real generalisation.
"""

import argparse
import json
import os
import random
import sqlite3
from datetime import date, timedelta

TODAY = date(2026, 11, 30)

# (product_id, name, category, price, warranty_months, final_sale)
PRODUCTS = [
    (1, "Wireless Mouse", "Electronics", 19.99, 12, 0),
    (2, "Mechanical Keyboard", "Electronics", 79.99, 12, 0),
    (3, "USB-C Hub", "Electronics", 29.99, 12, 0),
    (4, "Noise-Cancelling Headphones", "Electronics", 199.99, 12, 0),
    (5, "Webcam", "Electronics", 59.99, 12, 0),
    (6, "Running Shoes", "Footwear", 59.99, 0, 0),
    (7, "Hiking Boots", "Footwear", 129.99, 0, 0),
    (8, "Yoga Mat", "Fitness", 24.99, 0, 0),
    (9, "Water Bottle", "Fitness", 14.99, 0, 0),
    (10, "Resistance Bands", "Fitness", 19.99, 0, 1),
    (11, "Desk Lamp", "Home", 34.99, 0, 0),
    (12, "Office Chair", "Furniture", 149.99, 24, 0),
    (13, "Standing Desk", "Furniture", 399.99, 24, 0),
    (14, "Notebook Set", "Stationery", 9.99, 0, 1),
    (15, "Fountain Pen", "Stationery", 39.99, 0, 0),
    (16, "Backpack", "Accessories", 44.99, 0, 0),
    (17, "Travel Mug", "Accessories", 17.99, 0, 1),
    (18, "Smart Watch", "Electronics", 249.99, 12, 0),
    (19, "Bluetooth Speaker", "Electronics", 89.99, 12, 0),
    (20, "Bookshelf", "Furniture", 119.99, 24, 0),
]

FIRST_NAMES = ["Alice", "Bob", "Carla", "David", "Emma", "Farhan", "Grace", "Hiro",
               "Isha", "Jacob", "Karen", "Liam", "Meera", "Noah", "Olivia", "Priya",
               "Quinn", "Rahul", "Sofia", "Tariq"]
LAST_NAMES = ["Sharma", "Johnson", "Lee", "Martinez", "Patel", "Smith", "Chen", "Brown",
              "Nair", "Garcia", "Kim", "Ahmed", "Okafor", "Rossi", "Silva"]

STATUSES = ["Placed", "Shipped", "Delivered", "Cancelled", "Refunded"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]

# ---------------------------------------------------------------------------
# Policy documents: each paragraph after the title becomes a retrievable chunk
# ---------------------------------------------------------------------------

POLICY_DOCS = {
    "return_policy.txt": """Return Policy

Items can be returned within 30 days of delivery for a full refund, provided they are unused and in their original packaging. The 30-day window starts on the delivery date shown in your order history, not the order date.

Items marked Final Sale cannot be returned or exchanged. This includes clearance items such as the Resistance Bands, Notebook Set and Travel Mug.

To start a return, open your order history, choose the order and select Return Item. You will receive a prepaid return label by email.

Return shipping is free if the item arrived damaged or defective. For all other returns, a flat return shipping fee of $5.99 is deducted from your refund.""",

    "refund_policy.txt": """Refund Policy

Refunds are issued to the original payment method within 5 to 7 business days after the returned item reaches our warehouse and passes inspection.

If you paid with a gift card, the refund is added back to the same gift card balance rather than to a bank account.

Partial refunds may be issued for items returned with missing parts, signs of use or damaged original packaging.""",

    "cancellation_policy.txt": """Order Cancellation Policy

An order can be cancelled free of charge while its status is Placed, which means it has not yet left our warehouse. Cancel it from your order history or by contacting support.

Once an order has Shipped it can no longer be cancelled. Wait for it to be delivered and then start a standard return within the 30-day return window.

Cancelled orders are refunded in full, usually within 3 business days.""",

    "shipping_policy.txt": """Shipping Policy

Standard shipping takes 5 to 7 business days and express shipping takes 2 to 3 business days within the country.

Orders over $50 qualify for free standard shipping. Express shipping costs $12.99 regardless of order value.

As soon as an order ships, we email a tracking link. Tracking can take up to 24 hours to show the first update.

Deliveries can be delayed during holiday peaks and severe weather. If an order has not arrived 10 business days after shipping, contact support and we will investigate with the carrier.""",

    "international_shipping.txt": """International Shipping

We ship internationally to more than 40 countries. International delivery usually takes 10 to 15 business days.

Customs duties and import taxes are charged by the destination country and are paid by the customer on delivery. We cannot predict or refund these charges.

Some products, including items with lithium batteries, may be restricted in certain countries. Restricted items are removed at checkout.""",

    "warranty_policy.txt": """Warranty Policy

Electronics come with a 12-month warranty from the delivery date covering defects in materials and workmanship.

Furniture, including office chairs, desks and bookshelves, is covered by a 24-month warranty from the delivery date.

The warranty does not cover accidental damage, water damage, misuse or normal wear and tear. Footwear, fitness, stationery and accessories have no extended warranty beyond the 30-day return window.

To file a warranty claim, contact support with your order number, a description of the defect and a photo. Approved claims are resolved by repair, replacement or refund.""",

    "damaged_items.txt": """Damaged or Missing Items

If an item arrives damaged or a package is missing something, report it within 48 hours of delivery with photos of the item and the packaging.

We will send a free replacement or issue a full refund, including shipping costs. You do not need to return a damaged item unless we ask for it.""",

    "account_help.txt": """Account Help

To reset your password, select Forgot Password on the sign-in page and follow the link we email you. The link expires after 1 hour.

After 5 failed sign-in attempts your account is locked for 15 minutes. Contact support if you need it unlocked sooner.

You can change your email address, phone number and saved shipping addresses under Account Settings.""",

    "payment_faq.txt": """Payment FAQ

We accept Visa, Mastercard, American Express, debit cards, PayPal, Apple Pay and Google Pay.

Card details are processed by our payment provider and are never stored on our servers.

If a payment is declined, check with your bank before trying again. Repeated failed attempts can temporarily flag your account for a security review.""",

    "discounts_and_promotions.txt": """Discounts and Promotions

Newsletter subscribers get a 10% discount code for their first order.

Students and military members get 15% off with verification through our partner service.

Only one discount code can be used per order, and codes cannot be combined with other promotions unless the offer says so.

If an item's price drops within 14 days of your purchase, we will refund the difference. Contact support with your order number to request a price adjustment.""",

    "gift_cards.txt": """Gift Cards

Gift cards never expire and can be used on any product in our store.

Gift cards cannot be exchanged for cash or refunded, and they cannot be used to buy other gift cards.

A lost gift card can be replaced if you still have the purchase receipt showing the card number.""",

    "privacy_policy.txt": """Privacy Policy

We collect your name, contact details, shipping addresses and order history to process orders and provide support.

We never sell your personal data to third parties. Data is shared only with payment, shipping and analytics providers that help us run the store.

You can request a copy of your data or ask us to delete your account at any time. Deletion requests are completed within 30 days.""",
}

# ---------------------------------------------------------------------------
# SQLite database
# ---------------------------------------------------------------------------


def generate_sql_database(db_path: str, num_customers: int = 60, num_orders: int = 300,
                          seed: int = 42) -> None:
    rng = random.Random(seed)
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript("""
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY, first_name TEXT, last_name TEXT,
            email TEXT, city TEXT, joined_date TEXT
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL,
            warranty_months INTEGER, final_sale INTEGER
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY, customer_id INTEGER, product_id INTEGER,
            quantity INTEGER, total REAL, status TEXT, order_date TEXT, delivered_date TEXT,
            FOREIGN KEY(customer_id) REFERENCES customers(customer_id),
            FOREIGN KEY(product_id) REFERENCES products(product_id)
        );
    """)
    cur.execute("INSERT INTO meta VALUES ('today', ?)", (TODAY.isoformat(),))

    cities = ["Mumbai", "Delhi", "Bengaluru", "Pune", "London", "New York", "Toronto", "Sydney"]
    # A few fixed customers so the hand-written test questions can name real people
    fixed = [("Alice", "Sharma"), ("Grace", "Chen"), ("Rahul", "Patel"), ("Priya", "Okafor")]
    pool = [(f, l) for f in FIRST_NAMES for l in LAST_NAMES if (f, l) not in fixed]
    names = fixed + rng.sample(pool, num_customers - len(fixed))
    customers = []
    for cid, (first, last) in enumerate(names, start=1):
        joined = TODAY - timedelta(days=rng.randint(200, 1400))
        customers.append((cid, first, last, f"{first.lower()}.{last.lower()}@example.com",
                          rng.choice(cities), joined.isoformat()))
    cur.executemany("INSERT INTO customers VALUES (?, ?, ?, ?, ?, ?)", customers)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?)", PRODUCTS)

    orders = []
    for oid in range(1001, 1001 + num_orders):
        product = rng.choice(PRODUCTS)
        quantity = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
        age = rng.randint(0, 420)
        order_date = TODAY - timedelta(days=age)
        delivered = None
        if age <= 2:
            status = "Placed"
        elif age <= 6:
            status = rng.choice(["Placed", "Shipped", "Shipped"])
        else:
            status = rng.choices(["Delivered", "Cancelled", "Refunded"], weights=[8, 1, 1])[0]
        if status in ("Delivered", "Refunded"):
            delivered = order_date + timedelta(days=rng.randint(3, 8))
        orders.append((oid, rng.randint(1, num_customers), product[0], quantity,
                       round(product[3] * quantity, 2), status, order_date.isoformat(),
                       delivered.isoformat() if delivered else None))
    cur.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?)", orders)
    conn.commit()
    conn.close()


def generate_docs(docs_dir: str) -> None:
    os.makedirs(docs_dir, exist_ok=True)
    for old in os.listdir(docs_dir):
        if old.endswith(".txt"):
            os.remove(os.path.join(docs_dir, old))
    for filename, content in POLICY_DOCS.items():
        with open(os.path.join(docs_dir, filename), "w") as f:
            f.write(content)


# ---------------------------------------------------------------------------
# Router training set: templated queries (~600)
# ---------------------------------------------------------------------------

SQL_TEMPLATES = [
    "What is the status of order {oid}?", "Where is order {oid}?", "Has order {oid} shipped yet?",
    "Show me the details of order {oid}", "When was order {oid} placed?",
    "What did order #{oid} contain?", "Track order {oid}", "Who placed order {oid}?",
    "How much was order {oid}?", "Give me the delivery date for order {oid}",
    "Show all orders for customer {cid}", "List the orders placed by customer {cid}",
    "How many orders has customer {cid} made?", "How much has customer {cid} spent in total?",
    "What was customer {cid}'s most recent order?", "What has {name} ordered?",
    "Show {name}'s order history", "How many orders did {name} place?",
    "What is the total amount {name} has spent?", "What's the email for customer {cid}?",
    "Which city is customer {cid} in?", "How much does the {product} cost?",
    "What's the price of the {product}?", "Which products are in the {category} category?",
    "List all {category} products", "Show me all {status} orders", "How many orders are {status}?",
    "List orders with status {status}", "Which product sells the most?",
    "What are our top 5 best-selling products?", "How many orders were placed in {month}?",
    "Show the orders from {month}", "List the 10 most recent orders",
    "What's the most expensive product?", "How many customers do we have?",
    "What is the average order value?", "How many {product} orders have there been?",
]

VECTOR_TEMPLATES = [
    "What is your {topic} policy?", "Explain the {topic} policy", "How does {topic} work?",
    "Tell me about {topic}", "What are the rules for {topic}?", "Can you explain {topic}?",
    "I have a question about {topic}", "Where can I read about {topic}?",
]
VECTOR_TOPICS = ["return", "refund", "shipping", "international shipping", "warranty",
                 "cancellation", "gift card", "privacy", "discount", "payment", "price matching",
                 "damaged item", "account security", "express shipping"]
VECTOR_QUESTIONS = [
    "How long do I have to return something?", "Can I return a Final Sale item?",
    "Who pays for return shipping?", "How long do refunds take?", "Do you ship to other countries?",
    "How long does international delivery take?", "Who pays customs duties?",
    "Is shipping free?", "How much is express shipping?", "When will I get a tracking link?",
    "What does the warranty cover?", "Is water damage covered?", "How long is the furniture warranty?",
    "How do I file a warranty claim?", "How do I reset my password?", "Why is my account locked?",
    "How do I change my email address?", "Which payment methods do you take?",
    "Do you store my card details?", "What should I do if my payment is declined?",
    "Can I use two discount codes at once?", "Is there a student discount?",
    "Do newsletter subscribers get a discount?", "Do gift cards expire?",
    "Can I get cash for a gift card?", "What if my package arrives damaged?",
    "Something is missing from my package, what do I do?", "Do you sell my data?",
    "How do I delete my account?", "Can I cancel an order?", "How do I cancel an order?",
    "Can I cancel after an order has shipped?", "Do you refund the difference if a price drops?",
    "What happens if my delivery is late?", "Can I pay with Apple Pay?",
    "How do I start a return?", "Do refunds go back to my card?",
]

HYBRID_TEMPLATES = [
    "Can I return order {oid}?", "Is order {oid} still eligible for a return?",
    "Can order {oid} be returned under your return policy?", "Is it too late to return order {oid}?",
    "Is order {oid} still under warranty?", "Does the warranty cover order {oid}?",
    "Can I make a warranty claim on order {oid}?", "Can I still cancel order {oid}?",
    "Is it possible to cancel order {oid} now?", "Can customer {cid}'s last order be returned?",
    "Is customer {cid}'s most recent order still under warranty?",
    "Can {name} still return their latest order?", "Can {name} cancel their most recent order?",
    "Does {name}'s last order qualify for a refund?", "Is the {product} in order {oid} covered by warranty?",
    "Order {oid} hasn't arrived, what does your shipping policy say?",
    "Will I get a full refund if I return order {oid}?", "Can I get my money back for order {oid}?",
    "Is order {oid} past the return window?", "Order {oid} arrived broken, what are my options?",
]


def generate_labeled_queries(data_dir: str, seed: int = 42) -> None:
    rng = random.Random(seed)
    names = [f"{f} {l}" for f, l in rng.sample([(f, l) for f in FIRST_NAMES for l in LAST_NAMES], 30)]

    def fill(template):
        return template.format(
            oid=rng.randint(1001, 1300), cid=rng.randint(1, 60), name=rng.choice(names),
            product=rng.choice(PRODUCTS)[1], category=rng.choice(sorted({p[2] for p in PRODUCTS})),
            status=rng.choice(STATUSES), month=rng.choice(MONTHS), topic=rng.choice(VECTOR_TOPICS),
        )

    examples = set()
    for _ in range(6):
        for t in SQL_TEMPLATES:
            examples.add((fill(t), "sql"))
    for t in VECTOR_TEMPLATES:
        for topic in VECTOR_TOPICS:
            examples.add((t.format(topic=topic), "vector"))
    for q in VECTOR_QUESTIONS:
        examples.add((q, "vector"))
    for _ in range(10):
        for t in HYBRID_TEMPLATES:
            examples.add((fill(t), "hybrid"))

    rows = [{"query": q, "label": l} for q, l in sorted(examples)]
    rng.shuffle(rows)
    with open(os.path.join(data_dir, "labeled_queries.json"), "w") as f:
        json.dump(rows, f, indent=2)


# ---------------------------------------------------------------------------
# Router test set: hand-written, phrased unlike any template
# ---------------------------------------------------------------------------

ROUTER_TEST = [
    # sql
    ("Has #1042 gone out for delivery?", "sql"),
    ("I'd like an update on purchase 1077", "sql"),
    ("Pull up everything customer 31 has bought", "sql"),
    ("What's Grace Chen's order count?", "sql"),
    ("Total revenue from customer 8?", "sql"),
    ("Price check on the Standing Desk please", "sql"),
    ("Which of our items fall under Furniture?", "sql"),
    ("Count the orders that got cancelled", "sql"),
    ("Which orders were refunded?", "sql"),
    ("What did we sell the most of this year?", "sql"),
    ("Orders placed during March?", "sql"),
    ("Give me the last five orders that came in", "sql"),
    ("Who bought order 1188?", "sql"),
    ("Is 1203 delivered?", "sql"),
    ("Contact email of customer 44", "sql"),
    ("How many Smart Watch orders have we had?", "sql"),
    ("What's the dearest thing we sell?", "sql"),
    ("Number of customers on file?", "sql"),
    ("Show me order 1120's total", "sql"),
    ("Delivery date of 1099?", "sql"),
    ("What has Rahul Patel purchased from us?", "sql"),
    ("Mean spend per order?", "sql"),
    ("How many orders are still just placed?", "sql"),
    ("Cost of the Bluetooth Speaker?", "sql"),
    ("Where does customer 12 live?", "sql"),
    ("When did customer 25 last order?", "sql"),
    ("Is order no. 1150 on its way?", "sql"),
    ("List what Stationery we carry", "sql"),
    ("How many shipped orders are there right now?", "sql"),
    ("What is the largest order customer 3 has placed?", "sql"),
    # vector
    ("What's the deadline for sending something back?", "vector"),
    ("Are clearance items returnable?", "vector"),
    ("Do I have to pay to send an item back?", "vector"),
    ("When does my money come back after a return?", "vector"),
    ("Do you deliver abroad?", "vector"),
    ("Will I be charged import tax?", "vector"),
    ("At what order value is delivery free?", "vector"),
    ("How fast is express?", "vector"),
    ("Does the guarantee cover me dropping it?", "vector"),
    ("How many years is the desk warranty?", "vector"),
    ("I forgot my login password", "vector"),
    ("My account got locked, why?", "vector"),
    ("Is PayPal accepted?", "vector"),
    ("Are my card numbers kept on file?", "vector"),
    ("Can I stack promo codes?", "vector"),
    ("Do teachers or students get money off?", "vector"),
    ("Can I trade a gift card for money?", "vector"),
    ("My parcel came smashed, what now?", "vector"),
    ("Do you share personal information with anyone?", "vector"),
    ("How do I get my account erased?", "vector"),
    ("Is it possible to call off an order before it ships?", "vector"),
    ("What if my purchase gets cheaper the week after I buy it?", "vector"),
    ("Does the gift card have an end date?", "vector"),
    ("Package is overdue, what should I do?", "vector"),
    ("How long until tracking shows up?", "vector"),
    ("What isn't covered by the guarantee?", "vector"),
    ("Can I use Google Pay?", "vector"),
    ("Do refunds go to the gift card I paid with?", "vector"),
    ("Are batteries restricted abroad?", "vector"),
    ("How do I kick off a return?", "vector"),
    # hybrid
    ("I want to send back 1042, am I still within the window?", "hybrid"),
    ("Is 1188 returnable?", "hybrid"),
    ("Could order 1120 still be refunded?", "hybrid"),
    ("Is the guarantee still valid on purchase 1063?", "hybrid"),
    ("Would a defect in order 1015 be covered?", "hybrid"),
    ("Am I able to call off order 1297?", "hybrid"),
    ("Order 1295 - too late to cancel?", "hybrid"),
    ("Can customer 9 send back what they last bought?", "hybrid"),
    ("Is Grace Chen's latest purchase still under guarantee?", "hybrid"),
    ("Can Rahul Patel get a refund on his last order?", "hybrid"),
    ("My order 1150 came broken, what are my options?", "hybrid"),
    ("Order 1077 is late, what does the policy say?", "hybrid"),
    ("Has the return window closed for 1099?", "hybrid"),
    ("Does purchase 1203 qualify for a warranty repair?", "hybrid"),
    ("Can I still back out of order 1290?", "hybrid"),
    ("Will I get all my money back if I return 1033?", "hybrid"),
    ("Is the Office Chair in order 1210 still covered?", "hybrid"),
    ("Can customer 22 cancel their newest order?", "hybrid"),
    ("Is customer 40's latest order eligible to be returned?", "hybrid"),
    ("Am I too late to return order 1011?", "hybrid"),
    ("Can 1066 be sent back for a refund?", "hybrid"),
    ("Does the warranty still apply to order 1245?", "hybrid"),
    ("Is it possible to return the Webcam from order 1174?", "hybrid"),
    ("Can Priya Okafor still cancel her last order?", "hybrid"),
    ("Order 1222 is faulty, is it within warranty?", "hybrid"),
    ("What are my return options for order 1131?", "hybrid"),
    ("Can I cancel 1299 before it ships?", "hybrid"),
    ("Is order 1088 eligible for a refund?", "hybrid"),
    ("Order 1160: can I still return it?", "hybrid"),
    ("Is customer 17's last purchase still guaranteed?", "hybrid"),
]

# ---------------------------------------------------------------------------
# Retrieval evaluation: paraphrased questions + a phrase in the answering passage
# ---------------------------------------------------------------------------

RETRIEVAL_EVAL = [
    ("What's the deadline for sending something back?", "return_policy.txt", "within 30 days"),
    ("Are clearance items returnable?", "return_policy.txt", "Final Sale"),
    ("Do I have to pay to send an item back?", "return_policy.txt", "$5.99"),
    ("How do I kick off a return?", "return_policy.txt", "Return Item"),
    ("When does my money come back after a return?", "refund_policy.txt", "5 to 7 business days"),
    ("Do refunds go to the gift card I paid with?", "refund_policy.txt", "gift card balance"),
    ("Will I get less back if parts are missing?", "refund_policy.txt", "Partial refunds"),
    ("Is it possible to call off an order before it ships?", "cancellation_policy.txt", "while its status is Placed"),
    ("My order already shipped, can I still cancel it?", "cancellation_policy.txt", "no longer be cancelled"),
    ("How quickly is a cancelled order refunded?", "cancellation_policy.txt", "3 business days"),
    ("How long does normal delivery take?", "shipping_policy.txt", "5 to 7 business days"),
    ("At what order value is delivery free?", "shipping_policy.txt", "over $50"),
    ("How much does express cost?", "shipping_policy.txt", "$12.99"),
    ("How long until tracking shows up?", "shipping_policy.txt", "24 hours"),
    ("Package is overdue, what should I do?", "shipping_policy.txt", "10 business days"),
    ("Do you deliver abroad?", "international_shipping.txt", "more than 40 countries"),
    ("Will I be charged import tax?", "international_shipping.txt", "Customs duties"),
    ("Are batteries restricted abroad?", "international_shipping.txt", "lithium batteries"),
    ("How long is the guarantee on gadgets?", "warranty_policy.txt", "12-month warranty"),
    ("How many years is the desk warranty?", "warranty_policy.txt", "24-month warranty"),
    ("Does the guarantee cover me dropping it?", "warranty_policy.txt", "accidental damage"),
    ("What do I send to claim under warranty?", "warranty_policy.txt", "order number, a description"),
    ("My parcel came smashed, what now?", "damaged_items.txt", "within 48 hours"),
    ("Do I need to ship back a broken item?", "damaged_items.txt", "do not need to return"),
    ("I forgot my login password", "account_help.txt", "Forgot Password"),
    ("My account got locked, why?", "account_help.txt", "locked for 15 minutes"),
    ("Where do I change my email?", "account_help.txt", "Account Settings"),
    ("Is PayPal accepted?", "payment_faq.txt", "PayPal"),
    ("Are my card numbers kept on file?", "payment_faq.txt", "never stored"),
    ("My card keeps getting declined", "payment_faq.txt", "check with your bank"),
    ("Can I stack promo codes?", "discounts_and_promotions.txt", "Only one discount code"),
    ("Do students get money off?", "discounts_and_promotions.txt", "15% off"),
    ("What if my purchase gets cheaper the week after I buy it?", "discounts_and_promotions.txt", "within 14 days"),
    ("Does signing up for emails get me a deal?", "discounts_and_promotions.txt", "10% discount"),
    ("Does the gift card have an end date?", "gift_cards.txt", "never expire"),
    ("Can I trade a gift card for money?", "gift_cards.txt", "exchanged for cash"),
    ("I lost my gift card", "gift_cards.txt", "purchase receipt"),
    ("Do you share personal information with anyone?", "privacy_policy.txt", "never sell"),
    ("How do I get my account erased?", "privacy_policy.txt", "within 30 days"),
    ("What information do you keep about me?", "privacy_policy.txt", "order history"),
]


# Written after the query-expansion thesaurus was frozen, as an untuned check
RETRIEVAL_TEST = [
    ("I bought the wrong size, how many days until I can't swap it?", "return_policy.txt", "within 30 days"),
    ("Is there a charge if I just changed my mind and want to send it back?", "return_policy.txt", "$5.99"),
    ("Where do I get the label for posting an item back?", "return_policy.txt", "prepaid return label"),
    ("How many working days before the refund lands in my account?", "refund_policy.txt", "5 to 7 business days"),
    ("I returned something with the box ripped, do I still get everything back?", "refund_policy.txt", "Partial refunds"),
    ("Can I stop an order that hasn't left yet?", "cancellation_policy.txt", "while its status is Placed"),
    ("How long until I see the money from a cancelled order?", "cancellation_policy.txt", "3 business days"),
    ("What does express delivery cost?", "shipping_policy.txt", "$12.99"),
    ("Do I pay for shipping on a $70 order?", "shipping_policy.txt", "over $50"),
    ("It's been two weeks and my parcel still isn't here", "shipping_policy.txt", "10 business days"),
    ("Can you send orders to Germany?", "international_shipping.txt", "more than 40 countries"),
    ("Who covers the fees charged at the border?", "international_shipping.txt", "Customs duties"),
    ("For how long is my new headset covered against faults?", "warranty_policy.txt", "12-month warranty"),
    ("I spilled coffee on my keyboard, is that covered?", "warranty_policy.txt", "water damage"),
    ("What's the cover period on a bookshelf?", "warranty_policy.txt", "24-month warranty"),
    ("The box came crushed and the lamp inside is cracked", "damaged_items.txt", "within 48 hours"),
    ("How long does the password reset link last?", "account_help.txt", "expires after 1 hour"),
    ("I typed the wrong password too many times", "account_help.txt", "locked for 15 minutes"),
    ("Which cards can I use at checkout?", "payment_faq.txt", "Visa"),
    ("Do you hold onto my credit card number?", "payment_faq.txt", "never stored"),
    ("Is there a discount for people in the army?", "discounts_and_promotions.txt", "15% off"),
    ("Two coupons on one order, allowed?", "discounts_and_promotions.txt", "Only one discount code"),
    ("Will my gift card stop working next year?", "gift_cards.txt", "never expire"),
    ("Do you pass my details on to advertisers?", "privacy_policy.txt", "never sell"),
]


def generate_router_test(data_dir: str) -> None:
    with open(os.path.join(data_dir, "router_test.json"), "w") as f:
        json.dump([{"query": q, "label": l} for q, l in ROUTER_TEST], f, indent=2)


def generate_retrieval_eval(data_dir: str) -> None:
    for name, rows in (("retrieval_eval", RETRIEVAL_EVAL), ("retrieval_test", RETRIEVAL_TEST)):
        with open(os.path.join(data_dir, f"{name}.json"), "w") as f:
            json.dump([{"query": q, "relevant_doc": d, "answer_phrase": p} for q, d, p in rows], f, indent=2)


# ---------------------------------------------------------------------------
# End-to-end evaluation: facts computed straight from the database
# ---------------------------------------------------------------------------

def _order(conn, oid):
    return conn.execute(
        "SELECT o.*, p.name, p.category, p.warranty_months, p.final_sale, "
        "c.first_name || ' ' || c.last_name AS customer "
        "FROM orders o JOIN products p USING(product_id) JOIN customers c USING(customer_id) "
        "WHERE order_id = ?", (oid,)).fetchone()


def _return_ok(o) -> bool:
    if o["final_sale"] or o["status"] != "Delivered":
        return False
    return (TODAY - date.fromisoformat(o["delivered_date"])).days <= 30


def _warranty_ok(o) -> bool:
    if o["warranty_months"] == 0 or o["status"] != "Delivered":
        return False
    return (TODAY - date.fromisoformat(o["delivered_date"])).days <= o["warranty_months"] * 30.44


def generate_e2e_eval(data_dir: str, db_path: str, seed: int = 7) -> None:
    rng = random.Random(seed)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = []

    def add(query, route, include, exclude=()):
        rows.append({"query": query, "route": route, "must_include": list(include),
                     "must_exclude": list(exclude)})

    order_ids = [r[0] for r in conn.execute("SELECT order_id FROM orders ORDER BY order_id")]
    for oid in rng.sample(order_ids, 8):
        o = _order(conn, oid)
        add(f"What's the latest on order {oid}?", "sql", [o["status"], o["name"]])
    for cid in rng.sample(range(1, 61), 4):
        n = conn.execute("SELECT COUNT(*) FROM orders WHERE customer_id = ?", (cid,)).fetchone()[0]
        add(f"How many orders has customer {cid} placed?", "sql", [f"{n} order"])
        spent = conn.execute("SELECT COALESCE(SUM(total), 0) FROM orders WHERE customer_id = ? "
                             "AND status NOT IN ('Cancelled', 'Refunded')", (cid,)).fetchone()[0]
        add(f"How much has customer {cid} spent?", "sql", [f"${spent:,.2f}"])
    for p in rng.sample(PRODUCTS, 3):
        add(f"How much is the {p[1]}?", "sql", [f"${p[3]:,.2f}"])
    n_cancelled = conn.execute("SELECT COUNT(*) FROM orders WHERE status = 'Cancelled'").fetchone()[0]
    add("How many orders have been cancelled?", "sql", [f"{n_cancelled} order"])
    top = conn.execute("SELECT p.name FROM orders o JOIN products p USING(product_id) "
                       "GROUP BY p.name ORDER BY SUM(o.quantity) DESC LIMIT 1").fetchone()[0]
    add("What is our best-selling product?", "sql", [top])

    for q, doc, phrase in rng.sample(RETRIEVAL_EVAL, 12):
        add(q, "vector", [phrase])

    delivered = [r[0] for r in conn.execute("SELECT order_id FROM orders WHERE status = 'Delivered'")]
    recent = [oid for oid in delivered if _return_ok(_order(conn, oid))]
    older = [oid for oid in delivered if oid not in recent and not _order(conn, oid)["final_sale"]]
    for oid in rng.sample(recent, min(3, len(recent))) + rng.sample(older, 3):
        ok = _return_ok(_order(conn, oid))
        add(f"Can I still return order {oid}?", "hybrid",
            ["can still be returned"] if ok else ["can no longer be returned"])
    covered = [oid for oid in delivered if _order(conn, oid)["warranty_months"] > 0]
    expired = [oid for oid in covered if not _warranty_ok(_order(conn, oid))]
    no_warranty = [oid for oid in delivered if _order(conn, oid)["warranty_months"] == 0]
    in_warranty = [oid for oid in covered if oid not in expired]
    picks = (rng.sample(in_warranty, 2) + rng.sample(expired, min(1, len(expired)))
             + rng.sample(no_warranty, 1))
    for oid in picks:
        o = _order(conn, oid)
        expected = ("no extended warranty" if o["warranty_months"] == 0
                    else "is still under warranty" if _warranty_ok(o) else "no longer under warranty")
        add(f"Is order {oid} still under warranty?", "hybrid", [expected])
    placed = [r[0] for r in conn.execute("SELECT order_id FROM orders WHERE status = 'Placed'")]
    shipped = [r[0] for r in conn.execute("SELECT order_id FROM orders WHERE status IN ('Shipped', 'Delivered')")]
    for oid in rng.sample(placed, min(2, len(placed))):
        add(f"Can I cancel order {oid}?", "hybrid", ["can still be cancelled"])
    for oid in rng.sample(shipped, 2):
        add(f"Can I cancel order {oid}?", "hybrid", ["can no longer be cancelled"])

    conn.close()
    with open(os.path.join(data_dir, "e2e_eval.json"), "w") as f:
        json.dump(rows, f, indent=2)


def generate_all(data_dir: str = "data", seed: int = 42, verbose: bool = True) -> None:
    os.makedirs(data_dir, exist_ok=True)
    db_path = os.path.join(data_dir, "company.db")
    generate_sql_database(db_path, seed=seed)
    generate_docs(os.path.join(data_dir, "docs"))
    generate_labeled_queries(data_dir, seed=seed)
    generate_router_test(data_dir)
    generate_retrieval_eval(data_dir)
    generate_vector_eval(data_dir)
    generate_e2e_eval(data_dir, db_path)
    if verbose:
        counts = {}
        for name in ("labeled_queries", "router_test", "retrieval_eval", "e2e_eval"):
            with open(os.path.join(data_dir, f"{name}.json")) as f:
                counts[name] = len(json.load(f))
        print(f"Data written to '{data_dir}' (reference date {TODAY}):")
        print(f"  SQLite: 60 customers, {len(PRODUCTS)} products, 300 orders")
        print(f"  {len(POLICY_DOCS)} policy documents")
        print(f"  {counts['labeled_queries']} router training queries, "
              f"{counts['router_test']} hand-written router test queries")
        print(f"  {counts['retrieval_eval']} retrieval eval questions, "
              f"{counts['e2e_eval']} end-to-end eval questions")


def generate_vector_eval(data_dir: str) -> None:
    """Original document-level retrieval eval file, kept for backwards compatibility."""
    with open(os.path.join(data_dir, "vector_eval.json"), "w") as f:
        json.dump([{"query": q, "relevant_doc": d} for q, d, _ in RETRIEVAL_EVAL], f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic RAG router data")
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate_all(data_dir=args.data_dir, seed=args.seed)

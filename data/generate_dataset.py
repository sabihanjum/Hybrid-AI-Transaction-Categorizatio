"""
Synthetic transaction dataset generator.
Generates realistic transaction strings with noise, typos, and variations.
"""
import argparse
import random
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict
import re


# Merchant templates per category
MERCHANTS = {
    "Food & Dining": [
        "SWIGGY", "ZOMATO", "FOODPANDA", "UBEREATS", "DOMINOS", "PIZZA HUT",
        "MCDONALDS", "KFC", "SUBWAY", "BURGER KING", "STARBUCKS", "CAFE COFFEE DAY",
        "DUNKIN DONUTS", "HALDIRAMS", "BARBEQUE NATION", "MAINLAND CHINA"
    ],
    "Shopping": [
        "AMAZON", "FLIPKART", "MYNTRA", "AJIO", "MEESHO", "SNAPDEAL",
        "NYKAA", "LIFESTYLE", "WESTSIDE", "PANTALOONS", "SHOPPERS STOP",
        "RELIANCE TRENDS", "MAX FASHION", "H&M", "ZARA"
    ],
    "Groceries": [
        "BIGBASKET", "GROFERS", "BLINKIT", "DUNZO", "JIOMART", "DMART",
        "RELIANCE FRESH", "MORE SUPERMARKET", "SPENCERS", "NATURE'S BASKET",
        "STAR BAZAAR", "HYPERCITY"
    ],
    "Transportation": [
        "UBER", "OLA", "RAPIDO", "METRO", "IRCTC", "REDBUS", "MAKEMYTRIP",
        "GOIBIBO", "BUS TICKET", "RAILWAY", "CAB SERVICE", "AUTO"
    ],
    "Fuel": [
        "HP PETROL", "IOCL", "BPCL", "SHELL", "ESSAR", "RELIANCE PETROL",
        "BHARAT PETROLEUM", "INDIAN OIL", "FUEL STATION"
    ],
    "Utilities": [
        "ELECTRICITY BILL", "WATER BILL", "GAS BILL", "AIRTEL", "JIO",
        "VODAFONE", "BSNL", "ACT FIBERNET", "TATA SKY", "DISH TV",
        "MOBILE RECHARGE", "DTH RECHARGE"
    ],
    "Entertainment": [
        "NETFLIX", "AMAZON PRIME", "HOTSTAR", "SPOTIFY", "YOUTUBE PREMIUM",
        "PVR CINEMAS", "INOX", "BOOKMYSHOW", "GAANA", "SONY LIV",
        "ZEE5", "VOOT"
    ]
}

# Transaction prefixes
PREFIXES = ["UPI", "NEFT", "IMPS", "DEBIT", "CREDIT", "POS", "ATM", "PAYTM", "GPAY", "PHONEPE"]

# Noise patterns
NOISE_PATTERNS = [
    lambda m: m.replace(" ", ""),
    lambda m: m.replace(" ", "-"),
    lambda m: m.replace(" ", "_"),
    lambda m: m.lower(),
    lambda m: m.upper(),
    lambda m: re.sub(r'[AEIOU]', '', m),  # Remove vowels
    lambda m: m[:3] + m[3:].replace(" ", ""),
]


def generate_date() -> str:
    """Generate random date in various formats."""
    base_date = datetime.now() - timedelta(days=random.randint(0, 365))
    formats = [
        base_date.strftime("%d-%m-%y"),
        base_date.strftime("%d/%m/%Y"),
        base_date.strftime("%Y%m%d"),
        base_date.strftime("%d%b%y").upper(),
    ]
    return random.choice(formats)


def generate_amount() -> str:
    """Generate random transaction amount."""
    amount = random.choice([
        random.randint(50, 500),
        random.randint(500, 2000),
        random.randint(2000, 10000),
        round(random.uniform(100, 5000), 2)
    ])
    
    formats = [
        f"{amount}",
        f"INR {amount}",
        f"Rs {amount}",
        f"{amount} INR",
        f"RS.{amount}",
    ]
    return random.choice(formats)


def add_noise(text: str) -> str:
    """Add realistic noise to transaction string."""
    # Random noise application
    if random.random() < 0.3:
        text = random.choice(NOISE_PATTERNS)(text)
    
    # Add typos
    if random.random() < 0.15:
        chars = list(text)
        if len(chars) > 3:
            idx = random.randint(1, len(chars) - 2)
            chars[idx] = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
            text = ''.join(chars)
    
    return text


def generate_transaction(category: str, merchant: str) -> str:
    """Generate a single transaction string."""
    components = []
    
    # Add prefix (70% chance)
    if random.random() < 0.7:
        components.append(random.choice(PREFIXES))
    
    # Add merchant (always)
    merchant_text = add_noise(merchant)
    components.append(merchant_text)
    
    # Add transaction ID (40% chance)
    if random.random() < 0.4:
        txn_id = f"TXN{random.randint(100000, 999999)}"
        components.append(txn_id)
    
    # Add date (60% chance)
    if random.random() < 0.6:
        components.append(generate_date())
    
    # Add amount (80% chance)
    if random.random() < 0.8:
        components.append(generate_amount())
    
    # Join with random separator
    separator = random.choice([" ", "-", " - ", "/", " / "])
    transaction = separator.join(components)
    
    # Add extra noise patterns
    if random.random() < 0.2:
        transaction = transaction.replace(" ", "")
    
    return transaction


def generate_dataset(size: int, train_split: float = 0.8) -> tuple:
    """Generate complete dataset with train/test split."""
    data = []
    
    # Calculate samples per category
    categories = list(MERCHANTS.keys())
    samples_per_category = size // len(categories)
    
    for category in categories:
        merchants = MERCHANTS[category]
        
        for _ in range(samples_per_category):
            merchant = random.choice(merchants)
            transaction = generate_transaction(category, merchant)
            data.append({
                "raw_text": transaction,
                "category": category
            })
    
    # Shuffle
    random.shuffle(data)
    
    # Split
    split_idx = int(len(data) * train_split)
    train_data = data[:split_idx]
    test_data = data[split_idx:]
    
    return train_data, test_data


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic transaction dataset")
    parser.add_argument("--size", type=int, default=5000, help="Total dataset size")
    parser.add_argument("--train-split", type=float, default=0.8, help="Train split ratio")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    # Set seed for reproducibility
    random.seed(args.seed)
    
    print(f"Generating {args.size} synthetic transactions...")
    train_data, test_data = generate_dataset(args.size, args.train_split)
    
    # Convert to DataFrames
    train_df = pd.DataFrame(train_data)
    test_df = pd.DataFrame(test_data)
    
    # Save to CSV
    train_df.to_csv("data/train.csv", index=False)
    test_df.to_csv("data/test.csv", index=False)
    
    print(f"\nDataset generated successfully!")
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"\nCategory distribution (train):")
    print(train_df['category'].value_counts())
    print(f"\nSample transactions:")
    for _, row in train_df.head(10).iterrows():
        print(f"  {row['category']:20s} | {row['raw_text']}")


if __name__ == "__main__":
    main()

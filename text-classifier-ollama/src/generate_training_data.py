# src/generate_training_data.py
import json
import random
from faker import Faker

fake = Faker()

def generate_synthetic_data(num_examples=100):
    patterns = [
        # Payment issues
        ("{payment_method} payment failed for {amount}", ["payment", "error"]),
        ("Can't complete {payment_method} payment", ["payment", "error"]),
        ("Refund request for order {order_number}", ["payment", "refund"]),
        
        # Account issues  
        ("Can't login to my {account_type} account", ["account", "login", "error"]),
        ("Password reset not working for {email}", ["account", "password", "email"]),
        ("Two-factor authentication issue", ["account", "authentication", "security"]),
        
        # Technical issues
        ("{service} is down and not responding", ["technical", "error", "server"]),
        ("Error {error_code} when accessing {feature}", ["technical", "error"]),
        ("Slow performance on {platform}", ["technical", "performance"]),
        
        # Billing issues
        ("Invoice missing for {month} {year}", ["billing", "invoice"]),
        ("Billing address update needed", ["billing", "account"]),
        ("Payment method expiration notice", ["billing", "payment"]),
    ]
    
    training_data = []
    
    for _ in range(num_examples):
        pattern, tags = random.choice(patterns)
        
        # Fill in template variables
        text = pattern.format(
            payment_method=random.choice(["credit card", "PayPal", "bank transfer"]),
            amount=fake.random_number(digits=2),
            order_number=fake.random_number(digits=8),
            account_type=random.choice(["user", "admin", "premium"]),
            email=fake.email(),
            service=random.choice(["website", "API", "database", "server"]),
            error_code=random.choice(["404", "500", "503", "400"]),
            feature=random.choice(["dashboard", "checkout", "login", "search"]),
            platform=random.choice(["mobile app", "web app", "desktop app"]),
            month=fake.month_name(),
            year=fake.year()
        )
        
        training_data.append({
            "text": text,
            "tags": tags,
            "instruction": "Classify this support ticket"
        })
    
    return training_data

# Generate and save data
synthetic_data = generate_synthetic_data(100)
with open('data/synthetic_training.json', 'w') as f:
    json.dump(synthetic_data, f, indent=2)

print("✅ Generated 100 synthetic training examples")
"""
Sample Data Insertion Script for Product Matching Database
Run this script to populate the database with sample data
"""

import sqlite3
import json
from datetime import datetime, timedelta
import random
import uuid

DATABASE_PATH = "product_matching.db"

# Sample product database (simulating an e-commerce catalog)
PRODUCT_CATALOG = [
    # MacBooks and Apple Products
    {"id": 1, "name": "Apple MacBook Air M2", "category": "laptop", "price": 1099.00, "brand": "Apple"},
    {"id": 2, "name": "Apple MacBook Air M3", "category": "laptop", "price": 1299.00, "brand": "Apple"},
    {"id": 3, "name": "Apple MacBook Pro 14-inch M3", "category": "laptop", "price": 1999.00, "brand": "Apple"},
    {"id": 4, "name": "Apple MacBook Pro 16-inch M3 Pro", "category": "laptop", "price": 2499.00, "brand": "Apple"},
    {"id": 5, "name": "Apple iPad Air M2", "category": "tablet", "price": 599.00, "brand": "Apple"},
    
    # HP Laptops
    {"id": 6, "name": "HP Pavilion 15 Laptop", "category": "laptop", "price": 699.99, "brand": "HP"},
    {"id": 7, "name": "HP Pavilion 14 Laptop", "category": "laptop", "price": 649.99, "brand": "HP"},
    {"id": 8, "name": "HP Envy x360 15", "category": "laptop", "price": 899.99, "brand": "HP"},
    {"id": 9, "name": "HP Spectre x360 14", "category": "laptop", "price": 1399.99, "brand": "HP"},
    {"id": 10, "name": "HP EliteBook 840 G10", "category": "laptop", "price": 1599.00, "brand": "HP"},
    
    # Dell Laptops
    {"id": 11, "name": "Dell XPS 13 Laptop", "category": "laptop", "price": 1199.99, "brand": "Dell"},
    {"id": 12, "name": "Dell XPS 15 Laptop", "category": "laptop", "price": 1499.99, "brand": "Dell"},
    {"id": 13, "name": "Dell Inspiron 15 3000", "category": "laptop", "price": 549.99, "brand": "Dell"},
    {"id": 14, "name": "Dell Latitude 7430", "category": "laptop", "price": 1699.00, "brand": "Dell"},
    
    # Lenovo Laptops
    {"id": 15, "name": "Lenovo ThinkPad X1 Carbon Gen 11", "category": "laptop", "price": 1599.00, "brand": "Lenovo"},
    {"id": 16, "name": "Lenovo IdeaPad 3 15", "category": "laptop", "price": 479.99, "brand": "Lenovo"},
    {"id": 17, "name": "Lenovo Yoga 9i", "category": "laptop", "price": 1399.99, "brand": "Lenovo"},
    
    # ASUS Laptops
    {"id": 18, "name": "ASUS ROG Zephyrus G14 Gaming Laptop", "category": "laptop", "price": 1449.99, "brand": "ASUS"},
    {"id": 19, "name": "ASUS VivoBook 15", "category": "laptop", "price": 599.99, "brand": "ASUS"},
    {"id": 20, "name": "ASUS ZenBook 14", "category": "laptop", "price": 899.99, "brand": "ASUS"},
]

# Sample search queries with expected correct results
SAMPLE_QUERIES = [
    {
        "query": "macbook air m2",
        "correct_id": 1,
        "semantic_match_ids": [1, 2, 3, 6, 7, 11, 12, 4, 8, 15]
    },
    {
        "query": "macbook air",
        "correct_id": 1,
        "semantic_match_ids": [1, 2, 3, 4, 6, 7, 11, 12, 8, 9]
    },
    {
        "query": "hp pavilion 15",
        "correct_id": 6,
        "semantic_match_ids": [6, 7, 8, 13, 16, 19, 11, 12, 15, 17]
    },
    {
        "query": "hp pavilion",
        "correct_id": 6,
        "semantic_match_ids": [6, 7, 8, 13, 9, 10, 16, 19, 11, 15]
    },
    {
        "query": "macbook pro 14",
        "correct_id": 3,
        "semantic_match_ids": [3, 4, 1, 2, 12, 11, 15, 7, 6, 8]
    },
    {
        "query": "apple laptop",
        "correct_id": 1,
        "semantic_match_ids": [1, 2, 3, 4, 5, 11, 12, 6, 15, 7]
    },
    {
        "query": "budget laptop under 700",
        "correct_id": 6,
        "semantic_match_ids": [6, 7, 13, 16, 19, 11, 8, 15, 12, 1]
    },
    {
        "query": "dell xps",
        "correct_id": 11,
        "semantic_match_ids": [11, 12, 14, 13, 15, 1, 3, 6, 7, 8]
    },
    {
        "query": "lenovo thinkpad",
        "correct_id": 15,
        "semantic_match_ids": [15, 16, 17, 14, 11, 12, 6, 7, 8, 13]
    },
    {
        "query": "gaming laptop",
        "correct_id": 18,
        "semantic_match_ids": [18, 12, 11, 15, 3, 4, 14, 8, 9, 7]
    },
    {
        "query": "asus rog",
        "correct_id": 18,
        "semantic_match_ids": [18, 19, 20, 12, 11, 15, 3, 6, 7, 8]
    },
    {
        "query": "lightweight laptop for work",
        "correct_id": 11,
        "semantic_match_ids": [11, 15, 1, 2, 3, 20, 7, 6, 12, 14]
    },
]

def get_product_by_id(product_id):
    """Get product details by ID"""
    for product in PRODUCT_CATALOG:
        if product["id"] == product_id:
            return product
    return None

def generate_trace_id():
    """Generate unique trace ID"""
    return f"trace_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

def insert_sample_data(num_records=50, days_back=7):
    """Insert sample semantic search logs"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    inserted_count = 0
    
    for i in range(num_records):
        # Randomly select a query
        query_data = random.choice(SAMPLE_QUERIES)
        
        # Generate timestamp within last N days
        days_ago = random.randint(0, days_back - 1)
        hours_ago = random.randint(0, 23)
        minutes_ago = random.randint(0, 59)
        created_at = datetime.now() - timedelta(days=days_ago, hours=hours_ago, minutes=minutes_ago)
        
        # Get semantic search results (top 10 similar products)
        semantic_results = []
        for product_id in query_data["semantic_match_ids"][:10]:
            product = get_product_by_id(product_id)
            if product:
                semantic_results.append({
                    "id": product["id"],
                    "name": product["name"],
                    "category": product["category"],
                    "price": product["price"],
                    "score": round(random.uniform(0.75, 0.99), 2)
                })
        
        # Sort by score descending
        semantic_results.sort(key=lambda x: x["score"], reverse=True)
        
        # LLM selection - 80% correct, 20% incorrect
        if random.random() < 0.8:
            # Correct selection
            selected_product = get_product_by_id(query_data["correct_id"])
            feedback = "correct"
        else:
            # Incorrect selection (pick random from top 3)
            incorrect_ids = [r["id"] for r in semantic_results[:3] if r["id"] != query_data["correct_id"]]
            if incorrect_ids:
                selected_product = get_product_by_id(random.choice(incorrect_ids))
                feedback = "incorrect"
            else:
                selected_product = get_product_by_id(query_data["correct_id"])
                feedback = "correct"
        
        # Generate trace ID
        trace_id = generate_trace_id()
        
        try:
            cursor.execute("""
                INSERT INTO semantic_search_logs 
                (trace_id, input_query, semantic_results, llm_selected_item, feedback, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (
                trace_id,
                query_data["query"],
                json.dumps(semantic_results),
                json.dumps(selected_product),
                feedback,
                created_at.isoformat()
            ))
            inserted_count += 1
            
        except sqlite3.IntegrityError:
            # Skip duplicate trace_id
            continue
    
    conn.commit()
    conn.close()
    
    print(f"✅ Successfully inserted {inserted_count} records")
    return inserted_count

def view_recent_data(limit=10):
    """View recent data from database"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT trace_id, input_query, feedback, created_at
        FROM semantic_search_logs
        ORDER BY created_at DESC
        LIMIT ?
    """, (limit,))
    
    rows = cursor.fetchall()
    conn.close()
    
    print(f"\n📊 Recent {limit} Records:")
    print("-" * 100)
    
    for row in rows:
        trace_id, query, feedback, created_at = row
        print(f"Trace: {trace_id}")
        print(f"Query: {query}")
        print(f"Feedback: {feedback}")
        print(f"Time: {created_at}")
        print("-" * 100)

def get_statistics():
    """Get database statistics"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Total records
    cursor.execute("SELECT COUNT(*) FROM semantic_search_logs")
    total = cursor.fetchone()[0]
    
    # Correct feedback
    cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE feedback = 'correct'")
    correct = cursor.fetchone()[0]
    
    # Incorrect feedback
    cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE feedback = 'incorrect'")
    incorrect = cursor.fetchone()[0]
    
    # Records in last 7 days
    seven_days_ago = (datetime.now() - timedelta(days=7)).isoformat()
    cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE created_at >= ?", (seven_days_ago,))
    last_7_days = cursor.fetchone()[0]
    
    conn.close()
    
    accuracy = (correct / total * 100) if total > 0 else 0
    
    print("\n📈 Database Statistics:")
    print("=" * 60)
    print(f"Total Records: {total}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Last 7 Days: {last_7_days}")
    print("=" * 60)

def insert_single_record(query, semantic_results, llm_selected, feedback):
    """Insert a single record manually"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    trace_id = generate_trace_id()
    
    cursor.execute("""
        INSERT INTO semantic_search_logs 
        (trace_id, input_query, semantic_results, llm_selected_item, feedback, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        trace_id,
        query,
        json.dumps(semantic_results),
        json.dumps(llm_selected),
        feedback,
        datetime.now().isoformat()
    ))
    
    conn.commit()
    conn.close()
    
    print(f"✅ Inserted record with trace_id: {trace_id}")
    return trace_id

def clear_all_data():
    """Clear all data from the database (use with caution!)"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("DELETE FROM semantic_search_logs")
    cursor.execute("DELETE FROM optimization_runs")
    
    conn.commit()
    count = cursor.rowcount
    conn.close()
    
    print(f"🗑️  Cleared all data from database")

if __name__ == "__main__":
    print("🚀 Product Matching Database - Sample Data Generator")
    print("=" * 60)
    
    # Insert sample data
    print("\n1️⃣  Inserting sample data...")
    insert_sample_data(num_records=50, days_back=7)
    
    # Show statistics
    get_statistics()
    
    # View recent data
    view_recent_data(limit=5)
    
    print("\n✨ Sample data generation complete!")
    print("\nNext steps:")
    print("1. Run the FastAPI server: python main.py")
    print("2. View stats: curl http://localhost:8050/stats")
    print("3. Trigger optimization: curl -X POST http://localhost:8050/trigger-optimization")
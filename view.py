"""
Interactive Database Viewer for Product Matching System
View and analyze your semantic search logs
"""

import sqlite3
import json
from datetime import datetime, timedelta
from typing import Optional
import sys
import traceback

DATABASE_PATH = "product_matching.db"

class DatabaseViewer:
    def __init__(self, db_path=DATABASE_PATH):
        self.db_path = db_path
    
    def get_connection(self):
        """Get database connection"""
        return sqlite3.connect(self.db_path)
    
    def view_all_logs(self, limit: int = 50):
        """View all semantic search logs"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, trace_id, input_query, semantic_results, 
                   llm_selected_item, feedback, created_at
            FROM semantic_search_logs
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,))
        
        rows = cursor.fetchall()
        conn.close()
        
        print(f"\n{'='*100}")
        print(f"📊 ALL LOGS (Last {limit} records)")
        print(f"{'='*100}\n")
        
        for row in rows:
            self._print_log_entry(row)
    
    def view_by_query(self, query_text: str):
        """View logs matching a specific query"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, trace_id, input_query, semantic_results, 
                   llm_selected_item, feedback, created_at
            FROM semantic_search_logs
            WHERE input_query LIKE ?
            ORDER BY created_at DESC
        """, (f"%{query_text}%",))
        
        rows = cursor.fetchall()
        conn.close()
        # traceback.print_exc()
        print(f"\n{'='*100}")
        print(f"🔍 SEARCH RESULTS for: '{query_text}'")
        print(f"{'='*100}\n")
        
        if not rows:
            print("❌ No results found")
            return
        
        for row in rows:
            self._print_log_entry(row)
    
    def view_by_feedback(self, feedback_type: str):
        """View logs by feedback type (correct/incorrect)"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, trace_id, input_query, semantic_results, 
                   llm_selected_item, feedback, created_at
            FROM semantic_search_logs
            WHERE feedback = ?
            ORDER BY created_at DESC
        """, (feedback_type,))
        
        rows = cursor.fetchall()
        conn.close()
        
        print(f"\n{'='*100}")
        print(f"✅ {feedback_type.upper()} SELECTIONS")
        print(f"{'='*100}\n")
        
        for row in rows:
            self._print_log_entry(row)
    
    def view_by_date_range(self, days_back: int = 7):
        """View logs from last N days"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cutoff_date = (datetime.now() - timedelta(days=days_back)).isoformat()
        
        cursor.execute("""
            SELECT id, trace_id, input_query, semantic_results, 
                   llm_selected_item, feedback, created_at
            FROM semantic_search_logs
            WHERE created_at >= ?
            ORDER BY created_at DESC
        """, (cutoff_date,))
        
        rows = cursor.fetchall()
        conn.close()
        
        print(f"\n{'='*100}")
        print(f"📅 LOGS FROM LAST {days_back} DAYS")
        print(f"{'='*100}\n")
        
        for row in rows:
            self._print_log_entry(row)
    
    def view_single_log(self, trace_id: str):
        """View detailed single log entry"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        cursor.execute("""
            SELECT id, trace_id, input_query, semantic_results, 
                   llm_selected_item, feedback, created_at
            FROM semantic_search_logs
            WHERE trace_id = ?
        """, (trace_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if not row:
            print(f"❌ No log found with trace_id: {trace_id}")
            return
        
        print(f"\n{'='*100}")
        print(f"🔎 DETAILED LOG VIEW")
        print(f"{'='*100}\n")
        
        self._print_detailed_log(row)
    
    def get_statistics(self):
        """Get comprehensive statistics"""
        conn = self.get_connection()
        cursor = conn.cursor()
        
        # Total logs
        cursor.execute("SELECT COUNT(*) FROM semantic_search_logs")
        total = cursor.fetchone()[0]
        
        # Correct/Incorrect
        cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE feedback = 'correct'")
        correct = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE feedback = 'incorrect'")
        incorrect = cursor.fetchone()[0]
        
        cursor.execute("SELECT COUNT(*) FROM semantic_search_logs WHERE feedback IS NULL")
        no_feedback = cursor.fetchone()[0]
        
        # Last 7 days
        seven_days_ago = (datetime.now() - timedelta(days=7)).isoformat()
        cursor.execute("""
            SELECT COUNT(*) FROM semantic_search_logs 
            WHERE created_at >= ?
        """, (seven_days_ago,))
        last_7_days = cursor.fetchone()[0]
        
        # Date range
        cursor.execute("""
            SELECT MIN(created_at), MAX(created_at) 
            FROM semantic_search_logs
        """)
        date_range = cursor.fetchone()
        
        # Top queries
        cursor.execute("""
            SELECT input_query, COUNT(*) as count
            FROM semantic_search_logs
            GROUP BY input_query
            ORDER BY count DESC
            LIMIT 5
        """)
        top_queries = cursor.fetchall()
        
        conn.close()
        
        # Print statistics
        print(f"\n{'='*100}")
        print(f"📊 DATABASE STATISTICS")
        print(f"{'='*100}\n")
        
        print(f"Total Records: {total}")
        print(f"✅ Correct: {correct} ({correct/total*100:.1f}%)" if total > 0 else "✅ Correct: 0")
        print(f"❌ Incorrect: {incorrect} ({incorrect/total*100:.1f}%)" if total > 0 else "❌ Incorrect: 0")
        print(f"⏳ No Feedback: {no_feedback}")
        print(f"\n📅 Last 7 Days: {last_7_days} records")
        
        if date_range[0]:
            print(f"\n📆 Date Range:")
            print(f"   First: {date_range[0]}")
            print(f"   Latest: {date_range[1]}")
        
        print(f"\n🔥 Top 5 Queries:")
        for query, count in top_queries:
            print(f"   • {query}: {count} times")
        
        print(f"\n{'='*100}\n")
    
    def _print_log_entry(self, row):
        """Print a single log entry (compact view)"""
        log_id, trace_id, query, semantic_json, selected_json, feedback, created_at = row
        
        selected = json.loads(selected_json)
        semantic = json.loads(semantic_json)
        
        # Feedback emoji
        feedback_emoji = "✅" if feedback == "correct" else "❌" if feedback == "incorrect" else "⏳"
        
        print(f"ID: {log_id} | {feedback_emoji} {feedback or 'NO_FEEDBACK'}")
        print(f"Trace: {trace_id}")
        print(f"Query: \"{query}\"")
        print(f"LLM Selected: {selected.get('name', 'N/A')} (${selected.get('price', 'N/A')})")
        print(f"Top 3 Semantic Results:")
        for i, item in enumerate(semantic[:3], 1):
            print(f"   {i}. {item.get('name', 'N/A')} - Score: {item.get('score', 'N/A')}")
        print(f"Created: {created_at}")
        print(f"{'-'*100}\n")
    
    def _print_detailed_log(self, row):
        """Print detailed log entry"""
        log_id, trace_id, query, semantic_json, selected_json, feedback, created_at = row
        
        selected = json.loads(selected_json)
        semantic = json.loads(semantic_json)
        
        print(f"Log ID: {log_id}")
        print(f"Trace ID: {trace_id}")
        print(f"Created: {created_at}")
        print(f"\n📝 Query: \"{query}\"")
        print(f"\n🤖 LLM Selection:")
        print(f"   Name: {selected.get('name', 'N/A')}")
        print(f"   ID: {selected.get('id', 'N/A')}")
        print(f"   Price: ${selected.get('price', 'N/A')}")
        print(f"   Category: {selected.get('category', 'N/A')}")
        
        print(f"\n🔍 All Semantic Search Results ({len(semantic)} total):")
        for i, item in enumerate(semantic, 1):
            print(f"   {i}. {item.get('name', 'N/A')}")
            print(f"      ID: {item.get('id', 'N/A')} | Price: ${item.get('price', 'N/A')} | Score: {item.get('score', 'N/A')}")
        
        feedback_emoji = "✅" if feedback == "correct" else "❌" if feedback == "incorrect" else "⏳"
        print(f"\n{feedback_emoji} Feedback: {feedback or 'No feedback yet'}")
        print(f"\n{'='*100}\n")


def print_menu():
    """Print interactive menu"""
    print("\n" + "="*100)
    print("🗄️  DATABASE VIEWER - Product Matching System")
    print("="*100)
    print("\n1. View All Logs (Last 50)")
    print("2. View Logs by Date Range")
    print("3. View Correct Selections Only")
    print("4. View Incorrect Selections Only")
    print("5. Search Logs by Query Text")
    print("6. View Single Log by Trace ID")
    print("7. Show Statistics")
    print("8. Export to JSON")
    print("9. Exit")
    print("\n" + "="*100)


def export_to_json(output_file="export_logs.json"):
    """Export all logs to JSON file"""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT trace_id, input_query, semantic_results, 
               llm_selected_item, feedback, created_at
        FROM semantic_search_logs
        ORDER BY created_at DESC
    """)
    
    rows = cursor.fetchall()
    conn.close()
    
    logs = []
    for row in rows:
        logs.append({
            "trace_id": row[0],
            "input_query": row[1],
            "semantic_results": json.loads(row[2]),
            "llm_selected_item": json.loads(row[3]),
            "feedback": row[4],
            "created_at": row[5]
        })
    
    with open(output_file, 'w') as f:
        json.dump(logs, f, indent=2)
    
    print(f"\n✅ Exported {len(logs)} logs to {output_file}")


def interactive_mode():
    """Run interactive viewer"""
    viewer = DatabaseViewer()
    
    while True:
        print_menu()
        choice = input("Select an option (1-9): ").strip()
        
        if choice == "1":
            viewer.view_all_logs(limit=50)
        
        elif choice == "2":
            days = input("Enter number of days back (default 7): ").strip()
            days = int(days) if days.isdigit() else 7
            viewer.view_by_date_range(days_back=days)
        
        elif choice == "3":
            viewer.view_by_feedback("correct")
        
        elif choice == "4":
            viewer.view_by_feedback("incorrect")
        
        elif choice == "5":
            query = input("Enter query text to search: ").strip()
            viewer.view_by_query(query)
        
        elif choice == "6":
            trace_id = input("Enter trace ID: ").strip()
            viewer.view_single_log(trace_id)
        
        elif choice == "7":
            viewer.get_statistics()
        
        elif choice == "8":
            filename = input("Enter output filename (default: export_logs.json): ").strip()
            filename = filename or "export_logs.json"
            export_to_json(filename)
        
        elif choice == "9":
            print("\n👋 Goodbye!")
            break
        
        else:
            print("\n❌ Invalid choice. Please select 1-9.")
        
        input("\nPress Enter to continue...")


if __name__ == "__main__":
    # Check if database exists
    import os
    if not os.path.exists(DATABASE_PATH):
        print(f"Database not found at {DATABASE_PATH}")
        print("Please run the FastAPI server first to initialize the database.")
        sys.exit(1)
    
    # Run interactive mode
    interactive_mode()
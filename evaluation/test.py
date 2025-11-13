with open('test_queries.jsonl', 'r', encoding='utf-8') as f:
    first_line = f.readline()
    print("First 100 chars:", repr(first_line[:100]))
    print("\nChar at position 43:", repr(first_line[43]))
    print("Chars 40-50:", repr(first_line[40:50]))
    
    # Try parsing
    try:
        json.loads(first_line)
        print("\n✓ JSON parsed successfully!")
    except json.JSONDecodeError as e:
        print(f"\n✗ Error: {e}")
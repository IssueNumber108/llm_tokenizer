"""
Tokenizer Comparison Script with Cost & Storage Analysis
Tests different model tokenizers and analyzes the impact on costs and storage.
"""
from transformers import AutoTokenizer
import sys
from tabulate import tabulate

def get_test_examples():
    """
    Returns a list of test examples with descriptions.
    """
    return [
        ("Simple English", "Hello world!"),
        ("Longer Sentence", "The quick brown fox jumps over the lazy dog."),
        ("Technical/Code", "def calculate_sum(a, b): return a + b"),
        ("Chinese Text", "人工智能正在改变世界"),
        ("Spanish Text", "La inteligencia artificial está transformando el mundo"),
        ("Arabic Text", "الذكاء الاصطناعي يغير العالم"),
        ("Mixed Language", "Hello! 你好! Bonjour! مرحبا"),
        ("Emojis & Symbols", "🚀 AI is amazing! 🤖 #MachineLearning @OpenAI"),
        ("Numbers & Currency", "Price: $1,234.56 - Discount: 20% off!"),
        ("Long Paragraph", "Artificial intelligence is rapidly transforming industries worldwide. From healthcare to finance, AI systems are being deployed to solve complex problems and automate tasks that were once thought to require human intelligence."),
        ("JavaScript Code", "function greet(name) { console.log('Hello ' + name); }"),
        ("Math Expressions", "Einstein's equation: E=mc² where c ≈ 3×10⁸ m/s"),
        ("JSON Format", '{"name": "John", "age": 30, "city": "New York"}'),
        ("Markdown Text", "# Heading\n\n**Bold text** and *italic text* with [links](http://example.com)"),
        ("Whitespace Variations", "Multiple    spaces     and\ttabs"),
    ]

def get_pricing_info():
    """
    Returns approximate pricing per million tokens for popular models.
    Prices are approximate and may vary. Updated as of 2024.
    """
    return {
        "gpt_2": {"input": 0.0, "output": 0.0, "note": "Open source"},
        "llama_3": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "llama_2": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "mistral": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "gemma": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "deepseek_v3": {"input": 0.14, "output": 0.28, "note": "API pricing"},
        "qwen_2_5": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "phi_3": {"input": 0.0, "output": 0.0, "note": "Open source (self-hosted)"},
        "bert": {"input": 0.0, "output": 0.0, "note": "Open source"},
        "t5": {"input": 0.0, "output": 0.0, "note": "Open source"},
        # Commercial API comparisons
        "gpt_4": {"input": 30.0, "output": 60.0, "note": "OpenAI API"},
        "gpt_3_5": {"input": 0.50, "output": 1.50, "note": "OpenAI API"},
        "claude_3_opus": {"input": 15.0, "output": 75.0, "note": "Anthropic API"},
        "claude_3_sonnet": {"input": 3.0, "output": 15.0, "note": "Anthropic API"},
    }

def load_tokenizers():
    """
    Load all tokenizers. Returns a dict of {model_name: tokenizer or error}.
    """
    models = {
        "gpt_2": "openai-community/gpt2",
        "llama_3": "meta-llama/Llama-3.1-8B",
        "mistral": "mistralai/Mistral-7B-v0.1",
        "gemma": "google/gemma-7b",
        "deepseek_v3": "deepseek-ai/DeepSeek-V3",
        "qwen_2_5": "Qwen/Qwen2.5-7B",
        "phi_3": "microsoft/Phi-3-mini-4k-instruct",
        "bert": "bert-base-uncased",
        "t5": "t5-base",
    }

    tokenizers = {}
    print("Loading tokenizers...")
    print("=" * 80)

    for model_name, model_id in models.items():
        try:
            print(f"Loading {model_name}...", end=" ")
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tokenizers[model_name] = tokenizer
            print("✓")
        except Exception as e:
            print(f"✗ Error: {str(e)}")
            tokenizers[model_name] = None

    print("=" * 80)
    print()
    return tokenizers

def count_tokens(tokenizer, text):
    """
    Count tokens for given text using the tokenizer.
    
    Args:
        tokenizer: The tokenizer to use
        text: The text to tokenize
        
    Returns:
        int or str: Token count or "Error" if tokenization fails
    """
    try:
        tokens = tokenizer.encode(text, add_special_tokens=True)
        return len(tokens)
    except Exception as e:
        return "Error"

def calculate_cost_analysis(tokenizers, test_examples):
    """
    Calculate cost implications based on token counts.
    
    Args:
        tokenizers: Dict of model names to tokenizer objects
        test_examples: List of (description, text) tuples to test
    """
    pricing = get_pricing_info()

    print("\n" + "=" * 150)
    print("💰 COST ANALYSIS - API Pricing Impact")
    print("=" * 150)
    print("\nScenario: Processing 1 million documents (similar to test cases)")
    print("Assumption: Average response is 2x the input length\n")

    cost_data = []

    for model_name, tokenizer in tokenizers.items():
        if tokenizer is None:
            continue

        # Calculate total tokens for all test cases
        total_input_tokens = 0
        for _, text in test_examples:
            count = count_tokens(tokenizer, text)
            if count != "Error":
                total_input_tokens += count

        if total_input_tokens == 0:
            continue

        # Estimate for 1M documents
        avg_tokens_per_doc = total_input_tokens / len(test_examples)
        tokens_for_1m_docs = avg_tokens_per_doc * 1_000_000
        output_tokens = tokens_for_1m_docs * 2  # Assume 2x output

        # Get pricing
        price_info = pricing.get(model_name, {"input": 0.0, "output": 0.0, "note": "N/A"})

        # Calculate costs per million tokens
        input_cost = (tokens_for_1m_docs / 1_000_000) * price_info["input"]
        output_cost = (output_tokens / 1_000_000) * price_info["output"]
        total_cost = input_cost + output_cost

        # Format display name
        display_name = model_name.replace("_", "-").upper()

        cost_data.append([
            display_name,
            f"{avg_tokens_per_doc:.1f}",
            f"{tokens_for_1m_docs:,.0f}",
            f"${input_cost:,.2f}",
            f"${output_cost:,.2f}",
            f"${total_cost:,.2f}",
            price_info["note"]
        ])

    headers = ["Model", "Avg Tokens/Doc", "Total Input Tokens", "Input Cost", "Output Cost", "Total Cost", "Type"]
    print(tabulate(cost_data, headers=headers, tablefmt="grid"))

    # Cost comparison for popular APIs
    print("\n" + "=" * 150)
    print("📊 COMMERCIAL API COST COMPARISON (1M requests)")
    print("=" * 150)

    # Use gpt_2 as baseline tokenizer for commercial APIs
    gpt2_tokenizer = tokenizers.get("gpt_2")
    if gpt2_tokenizer:
        total_tokens = 0
        for _, text in test_examples:
            count = count_tokens(gpt2_tokenizer, text)
            if count != "Error":
                total_tokens += count

        avg_tokens = total_tokens / len(test_examples)
        input_tokens_1m = avg_tokens * 1_000_000
        output_tokens_1m = input_tokens_1m * 2

        commercial_data = []
        for model, prices in pricing.items():
            if "API" in prices.get("note", ""):
                input_cost = (input_tokens_1m / 1_000_000) * prices["input"]
                output_cost = (output_tokens_1m / 1_000_000) * prices["output"]
                total_cost = input_cost + output_cost

                # Format display name
                display_name = model.replace("_", "-").upper()

                commercial_data.append([
                    display_name,
                    f"${prices['input']:.2f}",
                    f"${prices['output']:.2f}",
                    f"${input_cost:,.2f}",
                    f"${output_cost:,.2f}",
                    f"${total_cost:,.2f}"
                ])

        headers = ["Model", "$/M Input", "$/M Output", "Input Cost", "Output Cost", "Total Cost"]
        print(tabulate(commercial_data, headers=headers, tablefmt="grid"))

def calculate_storage_analysis(tokenizers, test_examples):
    """
    Calculate storage implications based on token counts.
    
    Args:
        tokenizers: Dict of model names to tokenizer objects
        test_examples: List of (description, text) tuples to test
    """
    print("\n" + "=" * 150)
    print("💾 STORAGE ANALYSIS - Database & Vector Store Impact")
    print("=" * 150)

    storage_data = []

    for model_name, tokenizer in tokenizers.items():
        if tokenizer is None:
            continue

        total_tokens = 0
        total_chars = 0

        for _, text in test_examples:
            count = count_tokens(tokenizer, text)
            if count != "Error":
                total_tokens += count
                total_chars += len(text)

        if total_tokens == 0:
            continue

        # Storage calculations
        # Assume: 2 bytes per token ID, 768-dim embeddings (4 bytes per float)
        token_ids_storage = total_tokens * 2  # bytes
        embeddings_storage = total_tokens * 768 * 4  # bytes
        text_storage = total_chars * 1  # bytes (UTF-8)

        # Scale to 1M documents
        scale_factor = 1_000_000 / len(test_examples)
        token_ids_1m = token_ids_storage * scale_factor / (1024**3)  # GB
        embeddings_1m = embeddings_storage * scale_factor / (1024**3)  # GB
        text_1m = text_storage * scale_factor / (1024**3)  # GB
        total_storage = token_ids_1m + embeddings_1m + text_1m

        # Compression ratio
        compression_ratio = total_chars / total_tokens if total_tokens > 0 else 0

        # Format display name
        display_name = model_name.replace("_", "-").upper()

        storage_data.append([
            display_name,
            f"{total_tokens:,}",
            f"{compression_ratio:.2f}",
            f"{token_ids_1m:.2f}",
            f"{embeddings_1m:.2f}",
            f"{text_1m:.2f}",
            f"{total_storage:.2f}"
        ])

    headers = ["Model", "Total Tokens", "Chars/Token", "Token IDs (GB)", "Embeddings (GB)", "Text (GB)", "Total (GB)"]
    print(tabulate(storage_data, headers=headers, tablefmt="grid"))

    print("\n📝 Storage Notes:")
    print("  • Token IDs: Storage for token indices (2 bytes per token)")
    print("  • Embeddings: Vector embeddings for semantic search (768-dim, 4 bytes/float)")
    print("  • Text: Original text storage (UTF-8 encoding)")
    print("  • Calculations based on 1M documents scaled from test cases")

def compare_all_tokenizers(tokenizers, test_examples, single_text=None):
    """
    Compare all tokenizers across all test examples or a single text.
    
    Args:
        tokenizers: Dict of model names to tokenizer objects
        test_examples: List of (description, text) tuples to test
        single_text: Optional single text string to test instead of examples
    """
    if single_text:
        test_examples = [("Custom Input", single_text)]

    # Prepare data for the main comparison table
    table_data = []

    for description, text in test_examples:
        row = [description, len(text)]
        token_counts = []

        for model_name in tokenizers.keys():
            tokenizer = tokenizers[model_name]
            if tokenizer is None:
                row.append("N/A")
                token_counts.append(float('inf'))
            else:
                count = count_tokens(tokenizer, text)
                row.append(count if count != "Error" else "Error")
                token_counts.append(count if count != "Error" else float('inf'))

        # Add efficiency metrics
        valid_counts = [c for c in token_counts if c != float('inf') and c != "Error"]
        if valid_counts:
            min_tokens = min(valid_counts)
            max_tokens = max(valid_counts)
            avg_tokens = sum(valid_counts) / len(valid_counts)
            row.extend([min_tokens, max_tokens, f"{avg_tokens:.1f}"])
        else:
            row.extend(["N/A", "N/A", "N/A"])

        table_data.append(row)

    # Create headers with proper formatting
    formatted_headers = [name.replace("_", "-").upper() for name in tokenizers.keys()]
    headers = ["Test Case", "Chars"] + formatted_headers + ["Min", "Max", "Avg"]

    # Print main comparison table
    print("\n" + "=" * 150)
    print("📊 TOKENIZER COMPARISON TABLE")
    print("=" * 150)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))

    # Calculate summary statistics
    print("\n" + "=" * 150)
    print("📈 SUMMARY STATISTICS")
    print("=" * 150)

    summary_data = []
    for model_name in tokenizers.keys():
        tokenizer = tokenizers[model_name]
        if tokenizer is None:
            continue

        token_counts = []
        for _, text in test_examples:
            count = count_tokens(tokenizer, text)
            if count != "Error":
                token_counts.append(count)

        if token_counts:
            total_chars = sum(len(text) for _, text in test_examples)
            total_tokens = sum(token_counts)
            avg_tokens = sum(token_counts) / len(token_counts)
            chars_per_token = total_chars / total_tokens if total_tokens > 0 else 0

            # Format display name
            display_name = model_name.replace("_", "-").upper()

            summary_data.append([
                display_name,
                total_tokens,
                f"{avg_tokens:.1f}",
                f"{chars_per_token:.2f}",
                len(token_counts)
            ])

    summary_headers = ["Model", "Total Tokens", "Avg Tokens/Test", "Chars/Token", "Tests Completed"]
    print(tabulate(summary_data, headers=summary_headers, tablefmt="grid"))

    # Only run cost/storage analysis if using all test cases (not single text)
    if not single_text:
        calculate_cost_analysis(tokenizers, test_examples)
        calculate_storage_analysis(tokenizers, test_examples)
        print_key_insights()

def print_key_insights():
    """
    Print key insights about tokenization impact on costs and storage.
    """
    print("\n" + "=" * 150)
    print("🔑 KEY INSIGHTS: How Tokenization Affects Costs & Storage")
    print("=" * 150)

    insights = """
1. API COSTS (Pay-per-token models):
   • More tokens = Higher costs (linear relationship)
   • Example: GPT-4 charges $30 per 1M input tokens
   • A tokenizer that uses 20% more tokens → 20% higher costs
   • For 1M API calls, this difference can be thousands of dollars

2. CONTEXT WINDOW LIMITS:
   • Models have max token limits (e.g., 128K tokens)
   • Inefficient tokenizers consume context faster
   • More tokens = Less room for your actual content
   • May require splitting documents, increasing complexity

3. PROCESSING SPEED:
   • More tokens = Slower inference
   • Each token requires computation through the entire model
   • 20% more tokens ≈ 20% slower generation

4. STORAGE COSTS:
   • Vector databases store embeddings per token
   • Example: 768-dim embeddings × 4 bytes = 3KB per token
   • For 1M documents: Efficient tokenizer might save 100+ GB

5. MEMORY REQUIREMENTS:
   • More tokens = More GPU/RAM needed
   • Affects: Batch size, throughput, hardware costs
   • Critical for on-premise deployments

6. MULTILINGUAL EFFICIENCY:
   • English-focused tokenizers waste tokens on other languages
   • Chinese text might use 3-5x more tokens with GPT-2
   • Multilingual apps benefit greatly from efficient tokenizers

7. COMPRESSION RATIO (Chars/Token):
   • Higher = More efficient (more characters per token)
   • English: ~4-5 chars/token is good
   • Code: ~3-4 chars/token
   • Chinese: Varies widely (1-3 chars/token)

8. BUSINESS IMPACT:
   • High-volume applications (chatbots, translation, summarization)
   • 10% token reduction on 100M requests = Significant savings
   • Example: $50K/month → $45K/month = $60K annual savings

RECOMMENDATIONS:
✓ For English-heavy workloads: Modern models (LLaMA-3, Mistral) are efficient
✓ For multilingual: Use Qwen, DeepSeek, or other multilingual tokenizers
✓ For code generation: Test code-specific tokenizers
✓ For cost optimization: Compare tokenizers before committing to an API
✓ For storage planning: Account for embeddings (largest storage component)
"""
    print(insights)

def main():
    """
    Main function to run the tokenizer comparison.
    """
    print("\n" + "=" * 150)
    print("🔍 TOKENIZER COMPARISON TOOL - Cost & Storage Impact Analysis")
    print("=" * 150)

    # Load all tokenizers
    tokenizers = load_tokenizers()

    # Check if custom text is provided
    if len(sys.argv) > 1:
        custom_text = sys.argv[1]
        print(f"\nRunning comparison for custom input...")
        compare_all_tokenizers(tokenizers, None, single_text=custom_text)
    else:
        # Run all test examples
        test_examples = get_test_examples()
        print(f"\nRunning comprehensive analysis with {len(test_examples)} test cases...")
        compare_all_tokenizers(tokenizers, test_examples)

    print("\n" + "=" * 150)
    print("USAGE EXAMPLES:")
    print("-" * 150)
    print("Run full analysis with all test cases:")
    print("  python token_count.py")
    print("\nTest custom text:")
    print('  python token_count.py "Your custom text here"')
    print("=" * 150)
    print()

if __name__ == "__main__":
    main()
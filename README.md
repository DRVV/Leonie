# "Leonie" - AI-Powered Discord Expense Tracking Bot

This is a Discord bot that automatically tracks shared expenses and debts between friends in a Discord channel.

## Key Features

- **Receipt Image Analysis**: Uses GPT-4o vision to scan uploaded receipt/bill images and extract monetary amounts (supports both single and multiple bills in one image)
- **Smart Text Analysis**: Uses AI to understand debt-related messages like "I owe you $50" or "You paid for dinner" 
- **Automatic Debt Tracking**: Keeps running totals of who owes what to whom
- **Duplication Detection**: Uses AI to identify duplicate entries and conflicting statements
- **Final Summary**: Provides clear debt settlement summaries like "John owes Mary $25.50 total"

## How it works

1. Monitors a specific Discord channel (currently "Taiwan private money")
2. When someone posts a receipt image, it automatically analyzes and extracts the amount
3. When someone mentions debts in text, it uses AI to understand and track it
4. Periodically provides summaries showing who owes money to whom
5. Includes smart duplicate detection to avoid double-counting expenses

## Tech Stack

- **Python** - Main programming language
- **Discord.py** - Discord bot framework
- **OpenAI API (GPT-4o)** - AI for image analysis and text understanding
- **aiohttp** - Async HTTP client for image downloading
- **python-dotenv** - Environment variable management

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```

2. Create a `.env` file with your credentials:
   ```
   DISCORD_BOT_TOKEN=your_discord_bot_token
   OPENAI_API_KEY=your_openai_api_key
   OPENAI_MODEL=gpt-4o
   DEBUG_MODE=false
   ```

3. Run the bot:
   ```bash
   python main.py
   ```

## Features in Detail

### Image Analysis
- Automatically detects and extracts monetary amounts from receipt images
- Handles multiple receipts in a single image
- Supports various receipt formats and currencies (optimized for Taiwanese dollars)

### Text Understanding
- Interprets natural language debt statements
- Tracks who owes money to whom based on conversational context
- Maintains confidence levels for accuracy

### Debt Tracking
- Maintains running totals for each person
- Calculates net amounts owed between parties
- Provides final settlement summaries

### Duplication Prevention
- Uses AI to detect potentially duplicate entries
- Identifies conflicting debt statements
- Provides clear analysis of discrepancies

It's basically like having an AI accountant for your friend group's shared expenses!

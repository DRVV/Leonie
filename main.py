import os
import asyncio
import discord
import aiohttp
import base64
from openai import AsyncOpenAI
from dotenv import load_dotenv

load_dotenv()
TOKEN = os.getenv("DISCORD_BOT_TOKEN")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"

# Initialize OpenAI client
openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)

async def analyze_bill_image(image_url: str):
    """Analyze a bill image and extract the monetary amount using multimodal model
    
    Returns:
        - float: single amount if one bill/receipt detected
        - list[float]: list of amounts if multiple bills/receipts detected
        - 0.0: if no amount could be detected
    """
    try:
        # Download the image
        async with aiohttp.ClientSession() as session:
            async with session.get(image_url) as response:
                if response.status != 200:
                    print(f"❌ Failed to download image: {response.status}")
                    return 0.0
                
                image_data = await response.read()
                image_base64 = base64.b64encode(image_data).decode('utf-8')
        
        # Analyze the image with GPT-4o vision
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Analyze this bill/receipt image and extract the total amount. Please respond with ONLY the numerical amount (e.g., '25.50' or '100'). If you cannot determine the amount, respond with '0'. Note that some image might contain several bills/receipts. In this case respond with the list of amount, without the total amount. e.g. [100, 300, 400]"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{image_base64}"
                            }
                        }
                    ]
                }
            ],
            # max_tokens=50
        )
        
        # Extract the amount from the response
        amount_text = response.choices[0].message.content.strip()
        
        # Try to parse the response - could be single number or list
        try:
            import re
            import json
            
            # Check if it looks like a list (starts with [ and ends with ])
            if amount_text.startswith('[') and amount_text.endswith(']'):
                # Parse as JSON list
                try:
                    amounts_list = json.loads(amount_text)
                    if isinstance(amounts_list, list) and all(isinstance(x, (int, float)) for x in amounts_list):
                        return [float(x) for x in amounts_list if x > 0]  # Filter out zero amounts
                    else:
                        print(f"❌ Invalid list format in response: {amount_text}")
                        return 0.0
                except json.JSONDecodeError:
                    print(f"❌ Could not parse list format: {amount_text}")
                    return 0.0
            else:
                # Try to parse as single number
                # Remove currency symbols and other non-numeric characters except decimal point
                cleaned_amount = re.sub(r'[^\d.]', '', amount_text)
                amount = float(cleaned_amount) if cleaned_amount else 0.0
                return amount
                
        except ValueError:
            print(f"❌ Could not parse amount: {amount_text}")
            return 0.0
            
    except Exception as e:
        print(f"❌ Error analyzing bill image: {e}")
        return 0.0

async def get_llm_response_with_context(messages, target_author_name: str) -> str:
    """Generate a response using OpenAI LLM with context from recent messages"""
    try:
        # Build context from recent messages
        context_lines = []
        for msg in messages:
            context_lines.append(f"{msg.author.display_name}: {msg.content}")
        
        conversation_context = "\n".join(context_lines)
        latest_message = messages[-1]
        
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system", 
                    "content": "You are a helpful Discord bot assistant named Leonie. Respond in a friendly and conversational manner. You will be given recent conversation context to help you provide a more relevant response."
                },
                {
                    "role": "user", 
                    "content": f"Here's the recent conversation context:\n\n{conversation_context}\n\nPlease respond to the latest message from {target_author_name}: {latest_message.content}"
                }
            ],
            # max_tokens=500,
            # temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ Error generating LLM response: {e}")
        return f"Sorry {target_author_name}, I'm having trouble generating a response right now."

async def perform_final_analysis_with_llm(all_posts_and_results: list) -> str:
    """Perform final analysis using LLM to detect duplications and make conclusions"""
    try:
        # Prepare context for LLM
        context_lines = []
        for entry in all_posts_and_results:
            context_lines.append(f"--- Message from {entry['author']} ---")
            context_lines.append(f"Content: {entry['content']}")
            if entry['attachments']:
                context_lines.append(f"Attachments: {', '.join(entry['attachments'])}")
            if entry['analysis_result']:
                context_lines.append(f"Analysis Result: {entry['analysis_result']}")
            context_lines.append("")  # Empty line for separation
        
        full_context = "\n".join(context_lines)
        
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": """You are a financial analyst expert at detecting duplications and inconsistencies in expense/debt tracking.

Your task is to:
<task>
1. Analyze all posts and their analysis results for potential duplications
2. Look for the same amounts appearing in different messages (potential duplicates)
3. Check for inconsistencies where only part of an image might be valid
4. Identify any conflicting debt statements
5. Make a final conclusive statement about the true financial situation
</task>

Focus on:
<rules>
- Exact same monetary amounts across different messages
- References to "only part of image is valid"
- Contradictory statements about who owes whom
- Multiple claims about the same expense
- Provide a clear, structured analysis and final statement.
- Note that all amounts appearing is in Taiwanese dollar.
- The output must be VERY concise: should be less than 100 words.
- Only two people are concerned. Unknown debter or creditor should be assumed from the message poster.
</rules>

"""
                },
                {
                    "role": "user",
                    "content": f"""Please analyze all the following posts and their analysis results to detect duplications and provide a final statement:

{full_context}

Build a table that summarizes who owes what amount to whom. """
                }
            ]
        )
        
        return response.choices[0].message.content.strip()
        
    except Exception as e:
        print(f"❌ Error performing final analysis with LLM: {e}")
        return f"Error performing final analysis: {e}"

async def analyze_owing_statement_with_llm(message_content: str, author_name: str, all_users: set) -> dict:
    """Analyze a text message using LLM to extract owing/debt information"""
    try:
        users_list = list(all_users)
        users_context = ", ".join(users_list) if users_list else "unknown users"
        
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system", 
                    "content": """You are an expert at analyzing financial statements and debt information from casual text messages. 
                    Analyze the given message and extract who owes money to whom and how much.
                    
                    Return a JSON response with the following structure:
                    {
                        "has_debt_info": true/false,
                        "debtor": "person who owes money",
                        "creditor": "person who is owed money", 
                        "amount": numeric_amount_as_float,
                        "confidence": "high/medium/low",
                        "reasoning": "brief explanation of analysis"
                    }
                    
                    If no clear debt information is found, return has_debt_info as false.
                    Be conservative - only return high confidence results for clear statements.
                    Handle various phrasings like "I owe X", "X owes me", "paid for X", "X needs to pay me back", etc.
                    """
                },
                {
                    "role": "user", 
                    "content": f"""Message from {author_name}: "{message_content}"
                    
                    Known users in this conversation: {users_context}
                    
                    Please analyze this message for debt/owing information and respond with JSON only."""
                }
            ],
            # max_tokens=300,
            # temperature=0.1
        )
        
        response_text = response.choices[0].message.content.strip()
        
        # Try to parse JSON response
        import json
        try:
            # Extract JSON from response (in case there's extra text)
            import re
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                return result
            else:
                print(f"❌ No JSON found in LLM response: {response_text}")
                return {"has_debt_info": False}
        except json.JSONDecodeError as e:
            print(f"❌ Failed to parse LLM JSON response: {e}")
            print(f"Raw response: {response_text}")
            return {"has_debt_info": False}
            
    except Exception as e:
        print(f"❌ Error analyzing owing statement with LLM: {e}")
        return {"has_debt_info": False}

async def get_llm_response(message_content: str, author_name: str) -> str:
    """Generate a response using OpenAI LLM (legacy function, kept for compatibility)"""
    try:
        response = await openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {
                    "role": "system", 
                    "content": "You are a helpful Discord bot assistant named Leonie. Respond in a friendly and conversational manner."
                },
                {
                    "role": "user", 
                    "content": f"User {author_name} said: {message_content}"
                }
            ],
            # max_tokens=500,
            # temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"❌ Error generating LLM response: {e}")
        return f"Sorry {author_name}, I'm having trouble generating a response right now."

def main():
    # Check if tokens exist
    if not TOKEN:
        print("❌ DISCORD_BOT_TOKEN not found in environment variables")
        return
    
    if not OPENAI_API_KEY or OPENAI_API_KEY == "sk-...":
        print("❌ OPENAI_API_KEY not found or not set properly in environment variables")
        return

    # 👇 Change this to your target channel or thread name
    TARGET_CHANNEL_NAME = "一般"   # Japanese for "general"
    TARGET_CHANNEL_NAME = "Taiwan private money"   # Japanese for "general"

    intents = discord.Intents.default()
    intents.message_content = True  # needed to read message text
    client = discord.Client(intents=intents)

    @client.event
    async def on_ready():
        print(f"✅ Logged in as {client.user}")
        if DEBUG_MODE:
            print("🐛 DEBUG MODE ENABLED - Discord posting disabled, console logging only")
        
        try:
            # find the target channel or thread by name
            target_channel = None
            for guild in client.guilds:  # loop through servers the bot is in
                for channel in guild.text_channels:
                    if channel.name == TARGET_CHANNEL_NAME:
                        target_channel = channel
                        break
                for thread in guild.threads:  # also check active threads
                    if thread.name == TARGET_CHANNEL_NAME:
                        target_channel = thread
                        break
                if target_channel:
                    break

            if not target_channel:
                print(f"❌ Could not find channel or thread named '{TARGET_CHANNEL_NAME}'")
                await client.close()
                return

            print(f"📍 Found: {target_channel} in {target_channel.guild.name}")

            # fetch the recent messages (increase limit to get more history)
            messages = [m async for m in target_channel.history(limit=50)]
            if not messages:
                print("⚠️ No messages found in this channel/thread.")
                await client.close()
                return

            # Reverse to get chronological order (oldest first)
            messages = list(reversed(messages))
            
            # Filter out bot's own messages to avoid processing them
            non_bot_messages = [msg for msg in messages if msg.author != client.user]
            
            print(f"📝 Found {len(non_bot_messages)} non-bot messages to process")
            
            # Track debts: dict[author_name] = total_amount_owed
            debt_tracker = {}
            
            # First pass: collect all users at once (no incremental updates!)
            all_users = set()
            for msg in non_bot_messages:
                all_users.add(msg.author.display_name)
            
            print(f"👥 Found all posters (no bots): {', '.join(sorted(all_users))}")
            
            # Process each message with attachments
            processed_count = 0
            all_posts_and_results = []  # Store all posts and analysis results for final analysis
            
            for i, msg in enumerate(non_bot_messages):
                print(f"\n🔍 Processing message {i+1}/{len(non_bot_messages)} from {msg.author.display_name}")
                
                # Initialize post data for collection
                post_data = {
                    'author': msg.author.display_name,
                    'content': msg.content,
                    'attachments': [],
                    'analysis_result': None
                }
                
                # Check if message has image attachments
                image_attachments = [att for att in msg.attachments if att.content_type and att.content_type.startswith('image/')]
                
                if image_attachments:
                    print(f"🖼️ Found {len(image_attachments)} image attachment(s)")
                    
                    total_amount = 0.0
                    individual_amounts = []
                    
                    for att in image_attachments:
                        print(f"   Analyzing {att.filename}...")
                        amount = await analyze_bill_image(att.url)
                        
                        # Handle both single amounts and lists of amounts
                        if isinstance(amount, list):
                            # Multiple amounts detected
                            if len(amount) > 0:
                                amount_sum = sum(amount)
                                print(f"   ✅ Detected multiple amounts: {amount} (sum: ${amount_sum:.2f})")
                                total_amount += amount_sum
                                amounts_str = ", ".join([f"${amt:.2f}" for amt in amount])
                                individual_amounts.append(f"{att.filename}: [{amounts_str}] = ${amount_sum:.2f}")
                            else:
                                print(f"   ❌ Empty list of amounts in {att.filename}")
                                individual_amounts.append(f"{att.filename}: $0.00")
                        elif isinstance(amount, (int, float)) and amount > 0:
                            # Single amount detected
                            print(f"   ✅ Detected amount: ${amount:.2f}")
                            total_amount += amount
                            individual_amounts.append(f"{att.filename}: ${amount:.2f}")
                        else:
                            # No amount detected
                            print(f"   ❌ Could not detect amount in {att.filename}")
                            individual_amounts.append(f"{att.filename}: $0.00")
                    
                    # Add attachment info to post data
                    post_data['attachments'] = [att.filename for att in image_attachments]
                    
                    if total_amount > 0:
                        # Track credit (message author PAID this amount, so others owe them)
                        author_name = msg.author.display_name
                        if author_name not in debt_tracker:
                            debt_tracker[author_name] = 0.0
                        # Negative value means others owe this person (they are owed money)
                        debt_tracker[author_name] -= total_amount
                        
                        # Reply to the message with detailed analysis result or log to console if debug mode
                        if len(image_attachments) == 1:
                            reply_text = f"💰 Detected bill amount: ${total_amount:.2f}"
                        else:
                            reply_text = f"💰 **Individual amounts:**\n"
                            for individual in individual_amounts:
                                reply_text += f"• {individual}\n"
                            reply_text += f"**Total credit: ${total_amount:.2f}** {creditor} -> {}"
                        
                        # Store analysis result
                        post_data['analysis_result'] = reply_text
                        
                        if DEBUG_MODE:
                            print(f"   🐛 DEBUG MODE - Would reply: {reply_text}")
                        else:
                            await msg.reply(reply_text)
                        processed_count += 1
                        print(f"   ✅ {'[DEBUG] Logged reply' if DEBUG_MODE else 'Replied to message'} with amount: ${total_amount:.2f}")
                        
                        # Small delay to avoid rate limits
                        await asyncio.sleep(0.5)
                    else:
                        print(f"   ⚠️ No valid amounts detected in attachments")
                else:
                    # Use LLM to analyze text messages for debt/owing information
                    if msg.content.strip():  # Only analyze non-empty messages
                        print(f"   🤖 Analyzing text message with LLM: {msg.content[:50]}...")
                        
                        llm_result = await analyze_owing_statement_with_llm(
                            msg.content, 
                            msg.author.display_name, 
                            all_users
                        )
                        
                        if llm_result.get("has_debt_info", False):
                            confidence = llm_result.get("confidence", "unknown")
                            amount = llm_result.get("amount", 0.0)
                            debtor = llm_result.get("debtor", "")
                            creditor = llm_result.get("creditor", "")
                            reasoning = llm_result.get("reasoning", "")
                            
                            print(f"   ✅ LLM detected debt info - Confidence: {confidence}")
                            print(f"      Debtor: {debtor}, Creditor: {creditor}, Amount: ${amount:.2f}")
                            print(f"      Reasoning: {reasoning}")
                            
                            # Only process high confidence results to avoid false positives
                            if (confidence == "high" or confidence == "medium") and amount > 0:
                                # Simplified validation for two-person scenario
                                users_list = list(all_users)
                                message_author = msg.author.display_name
                                
                                # Find the other person (not the message author)
                                print('All users in this thread:', users_list)
                                other_person = None
                                for user in users_list:
                                    if user != message_author:
                                        other_person = user
                                        break
                            
                                
                                if other_person:
                                    # Simplify debtor/creditor assignment
                                    actual_debtor = debtor if debtor and debtor in users_list else other_person
                                    actual_creditor = creditor if creditor and creditor in users_list else other_person
                                    
                                    # If both are unknown, infer from context (assume other person owes message author)
                                    if not debtor and not creditor:
                                        actual_debtor = other_person
                                        actual_creditor = message_author
                                    
                                    # Update debt tracker based on LLM analysis
                                    if actual_debtor not in debt_tracker:
                                        debt_tracker[actual_debtor] = 0.0
                                    debt_tracker[actual_debtor] += amount
                                    
                                    if actual_creditor not in debt_tracker:
                                        debt_tracker[actual_creditor] = 0.0
                                    debt_tracker[actual_creditor] -= amount
                                    
                                    reply_text = f"🤖 **LLM Analysis**: {actual_debtor} owes {actual_creditor} ${amount:.2f}\n💡 *{reasoning}*"
                                    
                                    # Store analysis result
                                    post_data['analysis_result'] = reply_text
                                    
                                    if DEBUG_MODE:
                                        print(f"   🐛 DEBUG MODE - Would reply: {reply_text}")
                                    else:
                                        await msg.reply(reply_text)
                                    processed_count += 1
                                    print(f"   ✅ {'[DEBUG] Logged reply' if DEBUG_MODE else 'Replied'} with LLM analysis result")
                                    
                                    # Small delay to avoid rate limits
                                    await asyncio.sleep(0.5)
                                else:
                                    print(f"   ⚠️ Could not identify other person for two-person validation")
                            else:
                                print(f"   ⚠️ Low confidence ({confidence}) or invalid amount (${amount:.2f}), skipping")
                        else:
                            print(f"   ℹ️ No debt information detected by LLM")
                    else:
                        print(f"   ℹ️ Empty message, skipping analysis")
                
                # Add post data to collection (regardless of whether it had analysis results)
                all_posts_and_results.append(post_data)
            
            print(f"\n📊 Processing complete. Analyzed {processed_count} messages with bills.")
            
            # Perform final analysis with LLM to detect duplications and provide conclusions
            if all_posts_and_results:
                print(f"\n🔎 Performing final analysis on {len(all_posts_and_results)} posts to detect duplications...")
                
                final_analysis = await perform_final_analysis_with_llm(all_posts_and_results)
                
                # Post the final analysis
                final_analysis_message = f"🎯 **Final Analysis - Duplication Detection**\n\n{final_analysis}"
                
                if DEBUG_MODE:
                    print(f"🐛 DEBUG MODE - Would post final analysis: {final_analysis_message}")
                else:
                    print(f"Posting final analysis...")
                    await target_channel.send(final_analysis_message)
                print(f"✅ {'[DEBUG] Logged final' if DEBUG_MODE else 'Posted final'} analysis with duplication detection")
                
                # Small delay before posting debt summary
                await asyncio.sleep(1)
            
            # Calculate final debt summary
            if debt_tracker and len(all_users) >= 2:
                print("\n💳 Calculating final debt summary...")
                
                users_list = list(all_users)
                if len(users_list) == 2:
                    user1, user2 = users_list[0], users_list[1]
                    user1_owes = debt_tracker.get(user1, 0.0)
                    user2_owes = debt_tracker.get(user2, 0.0)
                    
                    net_amount = abs(user1_owes - user2_owes)
                    if net_amount > 0:
                        # Since negative values mean someone is owed money, we need to reverse the logic
                        if user1_owes < user2_owes:  # user1 has more negative = owed more money
                            final_summary = f"📋 **Final Tally**: {user2} owes {user1} ${net_amount:.2f} total"
                        else:
                            final_summary = f"📋 **Final Tally**: {user1} owes {user2} ${net_amount:.2f} total"
                    else:
                        final_summary = "📋 **Final Tally**: All debts are settled! 🎉"
                else:
                    # More than 2 users, show individual totals
                    summary_lines = ["📋 **Final Tally**:"]
                    for user, amount in debt_tracker.items():
                        if amount < 0:  # Negative means they are owed money (paid for others)
                            summary_lines.append(f"• Others owe {user}: ${abs(amount):.2f}")
                        elif amount > 0:  # Positive means they owe money
                            summary_lines.append(f"• {user} owes: ${amount:.2f}")
                    final_summary = "\n".join(summary_lines)
                
                if DEBUG_MODE:
                    print(f"🐛 DEBUG MODE - Would post final summary: {final_summary}")
                else:
                    print(f"Posting final summary: {final_summary}")
                    await target_channel.send(final_summary)
                print(f"✅ {'[DEBUG] Logged final' if DEBUG_MODE else 'Posted final'} debt summary")
            else:
                print("ℹ️ No debts to summarize")
            
            # Wait a moment to ensure message is sent
            await asyncio.sleep(1)
            await client.close()
            
        except Exception as e:
            print(f"❌ Error: {e}")
            await client.close()

    try:
        client.run(TOKEN)
    except Exception as e:
        print(f"❌ Failed to start bot: {e}")

if __name__ == "__main__":
    main()

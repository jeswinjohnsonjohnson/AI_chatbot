from trained_chatbot import hybrid_answer

print("\n🤖 IMPROVED UNIVERSITY AI CHATBOT (Hybrid + Spell Correction + Fallback)")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ").strip()

    if user_input.lower() in {"exit", "quit"}:
        print("Bot: Bye! 👋")
        break

    intent, answer, score = hybrid_answer(user_input)
    print(f"Bot ({intent}, {score:.2f}): {answer}\n")

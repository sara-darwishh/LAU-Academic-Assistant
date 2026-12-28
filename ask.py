"""Terminal version.   Run: python ask.py"""
from lau_assistant.pipeline import Assistant


def main():
    print("Loading...")
    try:
        assistant = Assistant()
    except RuntimeError as error:
        raise SystemExit(str(error))
    print("LAU Academic Assistant (unofficial). Type 'exit' to stop.")
    print("Don't type your name, ID or other personal details: questions go to an outside AI service.")
    while True:
        question = input("\nYour question: ").strip()
        if question.lower() == "exit":
            break
        try:
            result = assistant.answer(question)
        except ValueError as error:
            print(error)
            continue
        print(f"\n[{result.status}] {result.answer}")
        if result.reason:
            print(f"Why: {result.reason}")
        if result.note:
            print(f"Note: {result.note}")
        for source in result.sources:
            print(f"\n  Rule {source['rule_id']} – {source['title']}")
            print(f"  {source['document']}, {source['section']}, {source['subsection']} "
                  f"({source['academic_year']})")
            if source["wording"] == "condensed":
                print("  Condensed by this project from the official page. The quotes are from our text:")
            for quote in source["quotes"]:
                print(f"  \"{quote}\"")
            print(f"  {source['url']}")
        for problem in result.problems:
            print(f"\n  Blocked by '{problem['check']}': {problem['claim']}\n    {problem['detail']}")
        if result.error:
            print(f"  {result.error_type} problem: {result.error}")
        print(f"\n  {result.latency_s:.1f}s, {result.calls} API calls ({result.retries} retries), "
              f"{result.input_tokens + result.output_tokens} tokens")


if __name__ == "__main__":
    main()
